"""Scene compilation to shared finite surface geometry. No ray scheduling here."""
from dataclasses import dataclass,field
from importlib.resources import files
import copy,math,re
import numpy as np
from .models import rotation_xyz
from .arrays import Arrays
from .dispersion import refractive_index as index, sampled_law
from .surface_ops import _intersection,sag_gradient
from .finite_geometry import finite_hit

CATALOG=__import__('json').loads(files(__package__).joinpath('scene_catalog.json').read_text(encoding='utf-8'))
DEFAULTS={t['type']:t['defaults']for t in CATALOG['types']};NAMES={t['type']:t['name']for t in CATALOG['types']}
EPS=1e-7;OPS=Arrays('numpy')
def number(x,name,lo=-math.inf,hi=math.inf):
    if type(x)not in(int,float)or not math.isfinite(x)or not lo<=x<=hi:raise ValueError(name+': finite number outside allowed range')
    return x
def boolean(x,name):
    if type(x)is not bool:raise ValueError(name+': expected boolean')
    return x
def triple(x,name,limit=1e6):
    if not isinstance(x,list)or len(x)!=3:raise ValueError(name+': expected three numbers')
    return [number(v,name,-limit,limit)for v in x]
def iround(x):return int(math.floor(x+.5))

def normalize(raw):
    if not isinstance(raw,dict):raise ValueError('Scene must be an object')
    if raw.get('schema')=='ope-v03':raw=raw['scene']
    if raw.get('schema')not in(None,'ope-scene-v03'):raise ValueError('Unsupported scene schema')
    for k in ['source','settings','analysis','display','metadata']:
        if k in raw and not isinstance(raw[k],dict):raise ValueError(k+' must be an object')
    d=dict(schema='ope-scene-v03',id=str(raw.get('id')or'scene'),name=str(raw.get('name')or'Unnamed scene')[:100],source={**copy.deepcopy(CATALOG['source_defaults']),**copy.deepcopy(raw.get('source',{}))},settings={**CATALOG['trace_defaults'],**copy.deepcopy(raw.get('settings',{}))},
        analysis=dict(detector_id='',scan_span_pm=10,scan_samples=161,scan_samples_x=9,scan_samples_y=5,instrument_fwhm_pm=1),components=[],metadata=copy.deepcopy(raw.get('metadata',{})),display={'ray_colormap':raw.get('display',{}).get('ray_colormap','viridis')})
    d['analysis'].update(raw.get('analysis',{}));s=d['source'];st=d['settings']
    if d['display']['ray_colormap']not in('viridis','plasma','turbo'):raise ValueError('Unknown colormap')
    s['position']=triple(s['position'],'source position');s['rotation']=triple(s['rotation'],'source rotation',360)
    if s['kind']not in('finite','point')or s['shape']not in('rectangle','circle','ellipse'):raise ValueError('Invalid source kind/shape')
    for k in ['width_mm','height_mm']:number(s[k],k,.001,1000)
    for k in ['divergence_x_mrad','divergence_y_mrad']:number(s[k],k,0,1000)
    for k in ['samples_x','samples_y']:s[k]=iround(number(s[k],k,1,2049))
    for k,lo,hi in [('lambda_nm',100,10000),('span_pm',0,1e6),('spectrum_fwhm_pm',0,1e6)]:number(s[k],k,lo,hi)
    s['wavelength_count']=iround(number(s['wavelength_count'],'wavelength_count',1,15))
    from .illumination import validate_extensions
    validate_extensions(s)
    if s['shape']=='circle':s['height_mm']=s['width_mm']
    if s['wavelength_count']>1 and (s['lambda_nm']-s['span_pm']/1000<100 or s['lambda_nm']+s['span_pm']/1000>10000):raise ValueError('Source wavelength window out of range')
    for k,lo,hi in [('max_events',1,200),('max_distance_mm',.01,1e6),('min_relative_weight',1e-12,.1),('max_paths',100,5000000),('ambient_index',1,2)]:number(st[k],k,lo,hi)
    for k in ['max_events','max_paths']:st[k]=iround(st[k])
    boolean(st['fresnel_split'],'fresnel_split');items=raw.get('components')
    if st.get('propagation','nearest')not in('nearest','sequence'):raise ValueError('Unknown propagation strategy')
    if st.get('propagation')=='sequence':
        route=st.get('sequence')
        if not isinstance(route,list)or not 1<=len(route)<=200:raise ValueError('Sequential propagation requires an explicit surface route')
        for row in route:
            if not isinstance(row,dict)or not isinstance(row.get('surface_id'),str)or not isinstance(row.get('interaction'),str):raise ValueError('Invalid sequential surface route')
    if not isinstance(items,list)or len(items)>150:raise ValueError('Invalid component array')
    ids=set()
    for item in items:
        if not isinstance(item,dict)or item.get('type')not in DEFAULTS:raise ValueError('Unknown component type')
        typ=item['type'];ident=item.get('id')
        if not isinstance(ident,str)or not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',ident)or ident in ids:raise ValueError('Invalid/duplicate component ID')
        ids.add(ident);params=item.get('params',{})
        if not isinstance(params,dict):raise ValueError('Component params must be an object')
        p=copy.deepcopy(DEFAULTS[typ]);p.update({k:v for k,v in params.items()if k in p})
        for k,default in DEFAULTS[typ].items():
            if type(default)is bool:boolean(p[k],ident+'.'+k)
            elif type(default)in(int,float):number(p[k],ident+'.'+k,-1e6,1e6)
        for k in ['width_mm','height_mm','diameter_mm','thickness_mm','pitch_mm','length_mm','opening_mm','opening_width_mm','opening_height_mm']:
            if k in p:number(p[k],k,.0001,10000)
        if 'shape'in p and p['shape']not in(['circle','rectangle','annular','ellipse']if typ=='stop'else['circle','rectangle']):raise ValueError('Invalid aperture shape')
        if typ=='detector':
            if p.get('shape')=='circle'and p['width_mm']!=p['height_mm']:raise ValueError('Circular detector requires equal width and height')
            df=params.get('direction_filter',p.get('direction_filter','both'))
            if df not in ('both','forward','backward'):raise ValueError('Invalid detector direction_filter')
            p['direction_filter']=df
        if 'profile'in p and p['profile']not in('sphere','conic','cylinder_u','cylinder_v','zernike','grid_sag'):raise ValueError('Invalid surface profile')
        if typ == 'splitter' and p['shape'] == 'circle':
            diameter = params.get('width_mm', params.get('diameter_mm', p['width_mm']))
            p['diameter_mm'] = p['width_mm'] = p['height_mm'] = diameter
        if typ=='block'and p['shape']=='circle':p['height_mm']=p['width_mm']
        for k in ['reflectance','transmittance','te_efficiency','tm_efficiency']:
            if k in p:number(p[k],k,0,1)
        if typ=='splitter'and p['reflectance']+p['transmittance']>1+1e-12:raise ValueError('R+T exceeds one')
        if typ=='stop':
            number(p['inner_mm'],'inner_mm',0,10000)
            if p['shape']=='annular'and p['inner_mm']>=p['opening_mm']:raise ValueError('Invalid annulus')
        if typ in('lens','plate','prism'):
            validate_material(p['material'])
            number(p['index'],'index',.01,4)
        if typ in('lens','plate'):
            for wk in ('wedge_x_deg','wedge_y_deg'):
                p[wk]=number(p.get(wk,0.),ident+'.'+wk,-45,45)
            for ck in ('clear_diameter1_mm','clear_diameter2_mm'):
                if ck in params:p[ck]=number(params[ck],ident+'.'+ck,0,10000)
            for ak in ('a12_1','a14_1','a16_1','a12_2','a14_2','a16_2'):
                if ak in params:p[ak]=number(params[ak],ident+'.'+ak,-1e6,1e6)
        if typ in('lens','plate','prism','mirror','splitter'):
            from .surface_primitives import validate_grid_sag
            from .anisotropic_grin import validate_coating_spec
            for ak in ('a12','a14','a16'):
                if ak in params:p[ak]=number(params[ak],ident+'.'+ak,-1e6,1e6)
            for zkey in ('zernike_coeff_mm','zernike_coeff1_mm','zernike_coeff2_mm'):
                if zkey in params and params[zkey] is not None:
                    if not isinstance(params[zkey],(list,tuple)):raise ValueError(ident+'.'+zkey+' must be array')
                    p[zkey]=[number(v,ident+'.'+zkey,-1e4,1e4)for v in params[zkey]]
            if 'zernike_radius_mm' in params and params['zernike_radius_mm'] is not None:
                p['zernike_radius_mm']=number(params['zernike_radius_mm'],ident+'.zernike_radius_mm',.0001,10000)
            if 'zernike_indexing' in params:
                if params['zernike_indexing'] not in ('fringe','noll','osa'):raise ValueError('Invalid zernike_indexing')
                p['zernike_indexing']=params['zernike_indexing']
            for gkey in ('grid_sag','grid_sag1','grid_sag2'):
                if gkey in params and params[gkey] is not None:
                    p[gkey]=validate_grid_sag(params[gkey])
            if 'smm_coating' in params and params['smm_coating'] is not None:
                if not isinstance(params['smm_coating'],dict):raise ValueError('smm_coating must be an object')
                p['smm_coating']=validate_coating_spec(params['smm_coating'], f'{ident}.smm_coating')
            for ckey in ('coating','coating_front','coating_back'):
                if ckey in params and params[ckey] is not None:
                    p[ckey]=validate_coating_spec(params[ckey],f'{ident}.{ckey}')
        if typ=='prism':number(p['apex_deg'],'apex_deg',.001,179.9)
        if typ=='grating':
            from .scattering_ops import (
                validate_grating_orders_table,
                validate_grating_zones,
                validate_phase_poly,
                validate_scattering_table,
                validate_vls_coeffs,
            )
            has_poly = 'phase_poly' in params and params['phase_poly'] is not None
            number(p['grooves_mm'],'grooves_mm',0.0 if has_poly else .001,20000);number(p['order'],'order',-1000,1000)
            if p['grating_mode']not in('reflection','transmission'):raise ValueError('Unknown grating mode')
            for side in('before','after'):
                number(p['index_'+side],'index_'+side,1,4)
                validate_material(p['material_'+side])
            if p['order']!=int(p['order']):raise ValueError('Order must be an integer')
            if p['surface_mode']not in('flat','cylinder','astigmatism'):raise ValueError('Invalid grating figure')
            if 'radius_mm' in params:
                # Large finite radii represent weak curvature. Zero selects the plano base.
                p['radius_mm'] = number(params['radius_mm'], ident + '.radius_mm')
            if 'conic' in params:p['conic']=number(params['conic'],ident+'.conic',-1e6,1e6)
            if 'profile' in params:
                if params['profile'] not in ('sphere','conic','cylinder_u','cylinder_v'):raise ValueError('Invalid grating profile')
                p['profile']=params['profile']
            if 'phase_origin_rad' in params and params['phase_origin_rad'] is not None:
                p['phase_origin_rad']=number(params['phase_origin_rad'],ident+'.phase_origin_rad',-1e6,1e6)
            if 'vls_coeffs' in params and params['vls_coeffs'] is not None:
                p['vls_coeffs']=validate_vls_coeffs(params['vls_coeffs'],ident+'.vls_coeffs')
            if has_poly:
                p['phase_poly']=validate_phase_poly(params['phase_poly'],ident+'.phase_poly')
            if 'scattering_table' in params and params['scattering_table'] is not None:
                p['scattering_table']=validate_scattering_table(params['scattering_table'],ident+'.scattering_table')
            if 'orders' in params and params['orders'] is not None:
                p['orders']=validate_grating_orders_table(params['orders'],ident,p)
            if 'zones' in params and params['zones'] is not None:
                if p['surface_mode']!='flat' or abs(float(p.get('radius_mm',0.0)))>1e-12:
                    raise ValueError(ident+'.zones requires a planar grating (surface_mode="flat", radius_mm=0)')
                p['zones']=validate_grating_zones(params['zones'],ident,p)
        if typ=='jones':
            from .scattering_ops import validate_jones_spec, validate_jones_zones
            if p['shape']=='circle':
                diam_j=params.get('diameter_mm',params.get('width_mm',p['diameter_mm']))
                p['diameter_mm']=p['width_mm']=p['height_mm']=number(diam_j,ident+'.diameter_mm',.0001,10000)
            jspec=validate_jones_spec(params,ident,defaults=p)
            p.update(jspec)
            if 'zones' in params and params['zones'] is not None:
                p['zones']=validate_jones_zones(params['zones'],ident,p)
        if typ in('thin_lens','mla'):
            for k in ['focal_x_mm','focal_y_mm']:
                if abs(p[k])<.01:raise ValueError('Focal length magnitude must be >=.01 mm')
        for k in (['count_x','count_y']if typ=='mla'else['pixels_x','pixels_y']if typ=='detector'else[]):p[k]=iround(number(p[k],k,1,200 if typ=='mla'else 8192))
        if typ=='ideal_group'and min(abs(p['mx']),abs(p['my']))<.01:raise ValueError('Invalid magnification')
        if typ=='diffuser':
            if p['distribution']not in('gaussian','uniform_cone'):raise ValueError('Unknown angular distribution')
            for k in ['sigma_x_deg','sigma_y_deg']:number(p[k],k,0,10)
            number(p['cone_half_angle_deg'],'cone',0,85);p['samples']=iround(number(p['samples'],'samples',1,1024));p['seed']=iround(number(p['seed'],'seed',0,2147483647))
        if typ=='fp':
            for k,lo,hi in [('gap_mm',1e-6,1000),('gap_index',1,4),('reflectivity',0,.999999),('transmission_factor',0,1),('phase_rad',-1e6,1e6)]:number(p[k],k,lo,hi)
        d['components'].append(dict(id=ident,name=str(item.get('name')or NAMES[typ])[:100],type=typ,enabled=boolean(item.get('enabled',True),'enabled'),position=triple(item.get('position'),'position'),rotation=triple(item.get('rotation'),'rotation',360),params=p))
    a=d['analysis'];number(a['scan_span_pm'],'scan_span_pm',.001,100000);a['scan_samples']=iround(number(a['scan_samples'],'scan_samples',3,2001));a['scan_samples']+=int(a['scan_samples']%2==0)
    for k in ['scan_samples_x','scan_samples_y']:a[k]=iround(number(a[k],k,1,51))
    number(a['instrument_fwhm_pm'],'instrument_fwhm_pm',0,100000)
    if 'wave'in raw:
        from .scalar import normalize as wave_normalize
        d['wave']=wave_normalize(raw['wave'])
    return d

def validate_material(law):
    if isinstance(law, dict) and law.get('model') in ('tabulated', 'birefringent', 'grin'):
        from .dispersion import material_law
        material_law(law)
    elif not isinstance(law, str) or law not in CATALOG['materials']:
        raise ValueError('Unknown material')


def unit(x):
    x=np.asarray(x,dtype=np.float64);n=np.linalg.norm(x)
    if not n or not math.isfinite(n):raise ValueError('Zero/invalid direction')
    return x/n
def frame(position,rotation=None,normal=None,basis=None):
    if normal is not None:
        n=unit(normal);u=unit(np.asarray(basis if basis is not None else[1,0,0])-n*np.dot(n,basis if basis is not None else[1,0,0]));r=np.column_stack((u,np.cross(n,u),n))
    else:r=rotation_xyz(rotation or[0,0,0])
    return dict(p=np.array(position,dtype=float),u=r[:,0],v=r[:,1],n=r[:,2],r=r)
def local(p,f):return (np.asarray(p)-f['p'])@f['r']
def world(p,f):return np.asarray(p)@f['r'].T+f['p']
def direction(p,f):return np.asarray(p)@f['r'].T
def coeff(p,suffix=''):
    vals=[p.get('a'+str(n)+suffix,0)for n in(4,6,8,10,12,14,16)]
    while len(vals)>4 and vals[-1]==0:vals.pop()
    return vals
def sag(x,y,R=0,K=0,a=(),profile='sphere',zernike_coeff_mm=(),zernike_radius_mm=1.,zernike_indexing='fringe',grid_sag=None):
    if zernike_coeff_mm or grid_sag is not None or profile in ('zernike','grid_sag'):
        from .surface_primitives import scalar_sag
        return scalar_sag(x,y,R,K,a,profile,zernike_coeff_mm,zernike_radius_mm,zernike_indexing,grid_sag)
    q=x*x if profile=='cylinder_u'else y*y if profile=='cylinder_v'else x*x+y*y
    z=sag_gradient(np.asarray(x if profile!='cylinder_v'else 0.),np.asarray(y if profile!='cylinder_u'else 0.),0 if not R else 1/R,K,a,OPS)[0]
    if R and R*R-(1+K)*q< -1e-10:return float('nan')
    return float(z)
def bounds(qmax,R,K,a):
    return interval(0,qmax,R,K,a)

def interval(q0,q1,R,K,a):
    z0=sag(math.sqrt(q0),0,R,K,(),'cylinder_u');z1=sag(math.sqrt(q1),0,R,K,(),'cylinder_u')
    if not math.isfinite(z0+z1):return math.nan,math.nan
    lo=min(z0,z1);hi=max(z0,z1)
    for i,c in enumerate(a):x=c*q0**(i+2);y=c*q1**(i+2);lo+=min(x,y);hi+=max(x,y)
    return lo,hi

def valid_thickness(a,R1,K1,c1,R2,K2,c2,t):
    queue=[(0,a*a,0)];visits=0
    while queue:
        visits+=1
        if visits>16384:raise ValueError('Asphere thickness interval proof unresolved')
        lo,hi,depth=queue.pop();front=interval(lo,hi,R1,K1,c1);back=interval(lo,hi,R2,K2,c2)
        if not all(math.isfinite(v)and abs(v)<=1e6 for v in(*front,*back)):raise ValueError('Non-real or out-of-range asphere')
        if t+back[0]-front[1]>1e-5:continue
        mid=(lo+hi)/2
        if any(t+sag(math.sqrt(q),0,R2,K2,c2,'cylinder_u')-sag(math.sqrt(q),0,R1,K1,c1,'cylinder_u')<=1e-5 for q in(lo,mid,hi)):raise ValueError('Surfaces intersect or nonpositive edge thickness')
        if depth>=30:raise ValueError('Thickness too close to hit tolerance')
        queue.extend([(lo,mid,depth+1),(mid,hi,depth+1)])
def quadratic(a,b,c):
    if abs(a)<1e-20:return []if abs(b)<1e-20 else[-c/b]
    d=b*b-4*a*c
    if d<0:return []
    r=math.sqrt(d);q=-.5*(b+(r if b>=0 else-r));return sorted([q/a,c/q]if q else[-b/(2*a)])

@dataclass
class Hit:
    distance:float;p:np.ndarray;normal:np.ndarray;surface:dict=None;edge:bool=False;hit_frame:dict=None
def plane_hit(p,k,f):
    den=float(k@f['n'])
    if abs(den)<1e-14:return None
    t=float((f['p']-p)@f['n']/den)
    return Hit(t,p+k*t,f['n'].copy())if t>EPS else None

def _fast_conic_face(p,k,s,diameter):
    sf=s['f'];sp=sf['p'];sr=sf['r'];R=s['radius'];K=s['conic'];half=.5*diameter
    r00,r01,r02=float(sr[0,0]),float(sr[0,1]),float(sr[0,2])
    r10,r11,r12=float(sr[1,0]),float(sr[1,1]),float(sr[1,2])
    r20,r21,r22=float(sr[2,0]),float(sr[2,1]),float(sr[2,2])
    px,py,pz=float(p[0]),float(p[1]),float(p[2]);kx,ky,kz=float(k[0]),float(k[1]),float(k[2])
    vx=px-float(sp[0]);vy=py-float(sp[1]);vz=pz-float(sp[2])
    ox=vx*r00+vy*r10+vz*r20;oy=vx*r01+vy*r11+vz*r21;oz=vx*r02+vy*r12+vz*r22
    dx=kx*r00+ky*r10+kz*r20;dy=kx*r01+ky*r11+kz*r21;dz=kx*r02+ky*r12+kz*r22
    r2_lim=half*half+EPS
    if R==0:
        if -1e-30<dz<1e-30:return None,False
        t=-oz/dz
        if t<=EPS:return None,False
        qx=ox+t*dx;qy=oy+t*dy;qz=oz+t*dz
        if abs(qz)>2e-8:return None,False
        rq=qx*qx+qy*qy
        if rq>r2_lim:return None,False
        return Hit(t,p+t*k,sr[:,2].copy(),s),abs(math.sqrt(rq)-half)<EPS
    c=1./R
    aa=c*(dx*dx+dy*dy+(1.+K)*dz*dz)
    bb=2.*(c*(ox*dx+oy*dy+(1.+K)*oz*dz)-dz)
    cc=c*(ox*ox+oy*oy+(1.+K)*oz*oz)-2.*oz
    disc=bb*bb-4.*aa*cc
    if disc<0.:return None,False
    root=math.sqrt(disc);qq=-.5*(bb+(root if bb>=0. else -root))
    t1=qq/aa if abs(aa)>1e-30 else(-cc/bb if abs(bb)>1e-30 else 0.)
    t2=cc/qq if abs(qq)>1e-30 else 0.
    if t1>t2:t1,t2=t2,t1
    for t in(t1,t2):
        if t<=EPS:continue
        qx=ox+t*dx;qy=oy+t*dy;qz=oz+t*dz;rq=qx*qx+qy*qy
        if rq>r2_lim:continue
        sdisc=1.-(1.+K)*c*c*rq
        if sdisc<=1e-14:continue
        sq=math.sqrt(sdisc);zsag=c*rq/(1.+sq)
        if abs(qz-zsag)>2e-8:continue
        slope=c/sq;gx=qx*slope;gy=qy*slope;inv=1./math.sqrt(gx*gx+gy*gy+1.)
        nlx=-gx*inv;nly=-gy*inv;nlz=inv
        n=np.array([r00*nlx+r01*nly+r02*nlz,r10*nlx+r11*nly+r12*nlz,r20*nlx+r21*nly+r22*nlz])
        return Hit(t,p+t*k,n,s),abs(math.sqrt(rq)-half)<EPS
    return None,False

def conic_hit(p,k,f,R,K,profile,diameter,a=(),rectangle=None,zernike_coeff_mm=(),zernike_radius_mm=0.,zernike_indexing='fringe',grid_sag=None):
    if zernike_coeff_mm or grid_sag is not None or profile in ('zernike','grid_sag'):
        from .surface_primitives import intersect_general_surface
        lo=((np.asarray(p,float)-f['p'])@f['r'])[None,:];lk=(np.asarray(k,float)@f['r'])[None,:]
        c=0. if not R else 1./R;zrad=float(zernike_radius_mm or diameter/2.)
        lp,t,ln,ok=intersect_general_surface(lo,lk,c,K,a,profile=profile,zernike_coeff_mm=zernike_coeff_mm,zernike_radius_mm=zrad,zernike_indexing=zernike_indexing,grid_sag=grid_sag,signed=False,ops=OPS)
        if not bool(ok[0]) or float(t[0])<=EPS:return None
        qx,qy=float(lp[0,0]),float(lp[0,1]);half=diameter/2.
        inside=(abs(qx)<=rectangle[0]/2+EPS and abs(qy)<=rectangle[1]/2+EPS)if rectangle else(qx*qx+qy*qy<=half*half+EPS)
        if not inside:return None
        return Hit(float(t[0]),np.asarray(p,float)+float(t[0])*np.asarray(k,float),f['r']@np.asarray(ln[0],float))
    return finite_hit(p,k,f,R,K,profile,diameter,a,rectangle)

def euler_xyz(r):
    r=np.asarray(r,dtype=float)
    sy=float(np.clip(-r[2,0],-1.,1.));y=math.asin(sy)
    if abs(math.cos(y))>1e-8:x=math.atan2(r[2,1],r[2,2]);z=math.atan2(r[1,0],r[0,0])
    else:x=math.atan2(-r[1,2],r[1,1]);z=0.
    return np.rad2deg([x,y,z]).tolist()

class Object:
    def __init__(self,c):
        self.c=c;self.id=c['id'];self.type=c['type'];self.params=c['params'];self.f=frame(c['position'],c['rotation']);self.solid=self.type in('lens','plate','prism');self.stages=[];self._bs=None;self._plane=None;self._prism=None;self._wedged=False
    def stage(self,suffix='',**kw):
        p=self.params;s=dict(id=self.id+('_'+suffix if suffix else''),componentId=self.id,name=self.c['name']+(' · '+suffix if suffix else''),f=self.f,w=p.get('width_mm',p.get('diameter_mm',25)),h=p.get('height_mm',p.get('diameter_mm',25)),type='aperture');s.update(kw);self.stages.append(s);return s
    def contains(self,p):
        if self.type=='prism':return all((p-s['f']['p'])@s['f']['n']< -EPS for s in self.stages)
        if self.type not in('lens','plate'):return False
        u,v,z=local(p,self.f);a=self.params['diameter_mm']/2;f,b=self.stages[:2]
        zf=sag(u,v,f['radius'],f['conic'],f['asphere'],f['profile'],f.get('zernike_coeff_mm',()),f.get('zernike_radius_mm',a),f.get('zernike_indexing','fringe'),f.get('grid_sag'))
        if u*u+v*v>=a*a-EPS or z<=zf+EPS:return False
        if not self._wedged:
            zb=sag(u,v,b['radius'],b['conic'],b['asphere'],b['profile'],b.get('zernike_coeff_mm',()),b.get('zernike_radius_mm',a),b.get('zernike_indexing','fringe'),b.get('grid_sag'))
            return z<self.params['thickness_mm']+zb-EPS
        ub,vb,zb_l=local(p,b['f'])
        zb=sag(ub,vb,b['radius'],b['conic'],b['asphere'],b['profile'],b.get('zernike_coeff_mm',()),b.get('zernike_radius_mm',a),b.get('zernike_indexing','fringe'),b.get('grid_sag'))
        return zb_l<zb-EPS
    def hit(self,p,k):
        if self._plane is not None:
            ox,oy,oz,nx,ny,nz,ux,uy,uz,vx,vy,vz,is_circ,r2_max,hw_eps,hh_eps,s,n_vec=self._plane
            px,py,pz=float(p[0]),float(p[1]),float(p[2]);kx,ky,kz=float(k[0]),float(k[1]),float(k[2])
            den=kx*nx+ky*ny+kz*nz
            if -1e-14<den<1e-14:return None
            t=((ox-px)*nx+(oy-py)*ny+(oz-pz)*nz)/den
            if t<=EPS:return None
            dx=px+kx*t-ox;dy=py+ky*t-oy;dz=pz+kz*t-oz
            u0=dx*ux+dy*uy+dz*uz;v0=dx*vx+dy*vy+dz*vz
            if is_circ:
                if u0*u0+v0*v0>r2_max:return None
            elif abs(u0)>hw_eps or abs(v0)>hh_eps:return None
            return Hit(t,p+k*t,n_vec.copy(),s)
        c=self.c;v=self.params;typ=self.type;qs=[]
        if typ in('lens','plate'):
            a=v['diameter_mm']/2;diam=v['diameter_mm']
            for i,s in enumerate(self.stages[:2]):
                wedged_back=(i==1 and self._wedged)
                search_d=diam/max(.2,abs(float(s['f']['n']@self.f['n'])))if wedged_back else diam
                if not s['asphere']and s['profile']=='sphere'and not s.get('zernike_coeff_mm')and s.get('grid_sag')is None:
                    q,is_edge=_fast_conic_face(p,k,s,search_d)
                    if q:
                        if wedged_back:
                            uc,vc,_=local(q.p,self.f);rc2=uc*uc+vc*vc
                            if rc2>a*a+EPS:continue
                            is_edge=abs(math.sqrt(rc2)-a)<EPS
                        q.normal*=(-1 if i==0 else 1);q.edge=is_edge;qs.append(q)
                else:
                    q=conic_hit(p,k,s['f'],s['radius'],s['conic'],s['profile'],search_d,s['asphere'],None,s.get('zernike_coeff_mm',()),s.get('zernike_radius_mm',a),s.get('zernike_indexing','fringe'),s.get('grid_sag'))
                    if q:
                        if wedged_back:
                            uc,vc,_=local(q.p,self.f);rc2=uc*uc+vc*vc
                            if rc2>a*a+EPS:continue
                            edge_flag=abs(math.sqrt(rc2)-a)<EPS
                        else:
                            edge_flag=abs(np.linalg.norm(local(q.p,s['f'])[:2])-a)<EPS
                        q.surface=s;q.normal*=(-1 if i==0 else 1);q.edge=edge_flag;qs.append(q)
            sr=self.f['r'];sp=self.f['p']
            vx=float(p[0]-sp[0]);vy=float(p[1]-sp[1]);vz=float(p[2]-sp[2])
            kx,ky,kz=float(k[0]),float(k[1]),float(k[2])
            ox=vx*float(sr[0,0])+vy*float(sr[1,0])+vz*float(sr[2,0])
            oy=vx*float(sr[0,1])+vy*float(sr[1,1])+vz*float(sr[2,1])
            oz=vx*float(sr[0,2])+vy*float(sr[1,2])+vz*float(sr[2,2])
            dx=kx*float(sr[0,0])+ky*float(sr[1,0])+kz*float(sr[2,0])
            dy=kx*float(sr[0,1])+ky*float(sr[1,1])+kz*float(sr[2,1])
            dz=kx*float(sr[0,2])+ky*float(sr[1,2])+kz*float(sr[2,2])
            f,b=self.stages[:2]
            for t in quadratic(dx*dx+dy*dy,2.*(ox*dx+oy*dy),ox*ox+oy*oy-a*a):
                if t<=EPS:continue
                u=ox+t*dx;w=oy+t*dy;z=oz+t*dz
                zf=0. if f['radius']==0 and not f['asphere']else sag(u,w,f['radius'],f['conic'],f['asphere'],f['profile'])
                if not self._wedged:
                    zb=0. if b['radius']==0 and not b['asphere']else sag(u,w,b['radius'],b['conic'],b['asphere'],b['profile'])
                    if zf-EPS<=z<=v['thickness_mm']+zb+EPS:qs.append(Hit(t,p+k*t,unit(direction([u,w,0],self.f)),self.stages[2]))
                else:
                    hp=p+k*t;ub,vb,zb_loc=local(hp,b['f'])
                    zb_lim=0. if b['radius']==0 and not b['asphere']else sag(ub,vb,b['radius'],b['conic'],b['asphere'],b['profile'])
                    if z>=zf-EPS and zb_loc<=zb_lim+EPS:qs.append(Hit(t,hp,unit(direction([u,w,0],self.f)),self.stages[2]))
        elif self._prism is not None:
            px,py,pz=float(p[0]),float(p[1]),float(p[2]);kx,ky,kz=float(k[0]),float(k[1]),float(k[2])
            faces=self._prism
            for ox,oy,oz,nx,ny,nz,s,n_vec in faces:
                den=kx*nx+ky*ny+kz*nz
                if -1e-14<den<1e-14:continue
                t=((ox-px)*nx+(oy-py)*ny+(oz-pz)*nz)/den
                if t<=EPS:continue
                qp=p+k*t;hx,hy,hz=float(qp[0]),float(qp[1]),float(qp[2])
                edges=0;inside=True
                for tx,ty,tz,tnx,tny,tnz,_,_ in faces:
                    dist=(hx-tx)*tnx+(hy-ty)*tny+(hz-tz)*tnz
                    if dist>1e-6:inside=False;break
                    if -EPS<dist<EPS:edges+=1
                if inside:qs.append(Hit(t,qp,n_vec.copy(),s,edges>1))
        elif typ=='prism':
            for s in self.stages:
                q=plane_hit(p,k,s['f'])
                if q and all((q.p-t['f']['p'])@t['f']['n']<=1e-6 for t in self.stages):q.surface=s;q.edge=sum(abs((q.p-t['f']['p'])@t['f']['n'])<EPS for t in self.stages)>1;qs.append(q)
        elif typ=='ideal_group':
            for s in self.stages:
                q=plane_hit(p,k,s['f'])
                if q and np.all(abs(local(q.p,s['f'])[:2])<=np.array([s['w'],s['h']])/2+EPS):q.surface=s;qs.append(q)
        else:
            s=self.stages[0];q=None
            if typ in ('mirror','splitter') and(v['radius_mm']or any(coeff(v))or s.get('zernike_coeff_mm')or s.get('grid_sag')is not None):q=conic_hit(p,k,s['f'],v['radius_mm'],v['conic'],v['profile'],v['diameter_mm']if v['shape']=='circle'else math.hypot(v['width_mm'],v['height_mm']),coeff(v),[v['width_mm'],v['height_mm']]if v['shape']=='rectangle'else None,s.get('zernike_coeff_mm',()),s.get('zernike_radius_mm',0.),s.get('zernike_indexing','fringe'),s.get('grid_sag'))
            elif typ=='grating'and abs(float(v.get('radius_mm',0.0)))>1e-12:
                q=conic_hit(p,k,s['f'],float(v['radius_mm']),float(v.get('conic',0.0)),v.get('profile','sphere'),math.hypot(s['w'],s['h']),(),[s['w'],s['h']])
                if q:
                    phi=math.radians(v.get('groove_angle_deg',90.));g_nom=s['f']['v'] if abs(phi-0.5*math.pi)<1e-12 else (math.cos(phi)*s['f']['u']+math.sin(phi)*s['f']['v'])
                    groove=unit(g_nom-q.normal*float(g_nom@q.normal));q.hit_frame=dict(s['f'],n=q.normal,v=groove,u=unit(np.cross(groove,q.normal)))
            elif typ=='grating'and v['surface_mode']!='flat':
                a=v['surface_coefficient_nm']*1e-6;sy=-1 if v['surface_mode']=='astigmatism'else 0;l=local(p,s['f']);d=k@s['f']['r'];w=s['w'];h=s['h']
                for t in quadratic(-a*(4*d[0]**2/w**2+sy*4*d[1]**2/h**2),d[2]-a*(8*l[0]*d[0]/w**2+sy*8*l[1]*d[1]/h**2),l[2]-a*(4*l[0]**2/w**2+sy*4*l[1]**2/h**2)):
                    u,b=l[:2]+t*d[:2]
                    if t<=EPS or abs(u)>w/2+EPS or abs(b)>h/2+EPS:continue
                    du=8*a*u/w**2;dv=8*a*sy*b/h**2;n=unit(s['f']['n']-s['f']['u']*du-s['f']['v']*dv);groove=unit(s['f']['v']+s['f']['n']*dv);hf=dict(s['f'],n=n,v=groove,u=unit(np.cross(groove,n)));q=Hit(t,p+k*t,n,hit_frame=hf);break
            else:q=plane_hit(p,k,s['f'])
            if q:
                uv=local(q.p,s['f'])[:2];within=float(uv@uv)<=(s['w']/2)**2+EPS if s.get('circle')else abs(uv[0])<=s['w']/2+EPS and abs(uv[1])<=s['h']/2+EPS
                if within:q.surface=s;qs.append(q)
        qs.sort(key=lambda q:q.distance)
        if len(qs)>1 and abs(qs[0].distance-qs[1].distance)<EPS:qs[0].edge=True
        return qs[0]if qs else None

def compile_scene(raw):
    scene=normalize(raw);objects=[];stages=[];components=[];s=scene['source']
    for c in scene['components']:
        if not c['enabled']:continue
        o=Object(c);p=o.params;f=o.f;typ=o.type
        if o.solid:
            for lam in [s['lambda_nm']-s['span_pm']/1000 if s['wavelength_count']>1 else s['lambda_nm'],s['lambda_nm']+s['span_pm']/1000 if s['wavelength_count']>1 else s['lambda_nm']]:index(p['material'],lam,p['index'])
        if typ in('lens','plate'):
            R1=0 if typ=='plate'else p['radius1_mm'];R2=0 if typ=='plate'else p['radius2_mm'];K1=0 if typ=='plate'else p['conic1'];K2=0 if typ=='plate'else p['conic2'];a1=[]if typ=='plate'else coeff(p,'_1');a2=[]if typ=='plate'else coeff(p,'_2');profile=p.get('profile','sphere');a=p['diameter_mm']/2
            wx=float(p.get('wedge_x_deg',0.));wy=float(p.get('wedge_y_deg',0.))
            wedged=abs(wx)>1e-12 or abs(wy)>1e-12;o._wedged=wedged
            tilt_drop=a*math.hypot(math.tan(math.radians(wy))/max(1e-6,math.cos(math.radians(wx))),math.tan(math.radians(wx)))if wedged else 0.
            valid_thickness(a,R1,K1,a1,R2,K2,a2,p['thickness_mm']-tilt_drop)
            r_back=f['r']@rotation_xyz([wx,wy,0.])if wedged else f['r']
            rot_back=euler_xyz(r_back)if wedged else list(c['rotation'])
            f_back=dict(p=world([0,0,p['thickness_mm']],f),u=r_back[:,0],v=r_back[:,1],n=r_back[:,2],r=r_back)
            cr1=p['clear_diameter1_mm']/2 if p.get('clear_diameter1_mm',0)>0 else None
            cr2=p['clear_diameter2_mm']/2 if p.get('clear_diameter2_mm',0)>0 else None
            zc1=tuple(p.get('zernike_coeff1_mm',p.get('zernike_coeff_mm',())))
            zc2=tuple(p.get('zernike_coeff2_mm',()))
            zrad=float(p.get('zernike_radius_mm',a))
            zidx=p.get('zernike_indexing','fringe')
            gs1=p.get('grid_sag1',p.get('grid_sag'))
            gs2=p.get('grid_sag2')
            common_coating = p.get('coating', p.get('smm_coating'))
            cf_front=p.get('coating_front',common_coating)
            cf_back=p.get('coating_back',common_coating)
            o.stage('front',type='refract',circle=True,radius=R1,conic=K1,asphere=a1,profile=profile,face='front',clear_r=cr1,rotation_deg=list(c['rotation']),zernike_coeff_mm=zc1,zernike_radius_mm=zrad,zernike_indexing=zidx,grid_sag=gs1,coating=cf_front)
            o.stage('back',type='refract',circle=True,f=f_back,radius=R2,conic=K2,asphere=a2,profile=profile,face='back',clear_r=cr2,rotation_deg=rot_back,zernike_coeff_mm=zc2,zernike_radius_mm=zrad,zernike_indexing=zidx,grid_sag=gs2,coating=cf_back)
            o.stage('edge',type='cylinder',circle=True,face='edge',thickness=p['thickness_mm'],profile=profile)
            from .surface_primitives import freeform_sag_bounds
            z1=freeform_sag_bounds(a,a,R1,K1,a1,profile,zc1,zrad,zidx,gs1)if(zc1 or gs1 is not None)else bounds(a*a,R1,K1,a1)
            z2=freeform_sag_bounds(a,a,R2,K2,a2,profile,zc2,zrad,zidx,gs2)if(zc2 or gs2 is not None)else bounds(a*a,R2,K2,a2)
            zlo=min(0.,z1[0],p['thickness_mm']-tilt_drop+z2[0]);zhi=max(p['thickness_mm']+tilt_drop,p['thickness_mm']+tilt_drop+z2[1]);zc=.5*(zlo+zhi);hz=.5*(zhi-zlo);cpt=world([0.,0.,zc],f);rb=math.hypot(a,hz)+1e-2
            o._bs=(float(cpt[0]),float(cpt[1]),float(cpt[2]),rb,rb*rb)
        elif typ=='prism':
            w=p['width_mm'];h=w/(2*math.tan(math.radians(p['apex_deg']/2)));half=p['height_mm']/2;vs=np.array([world(q,f)for q in[[-w/2,-half,0],[w/2,-half,0],[0,-half,h],[-w/2,half,0],[w/2,half,0],[0,half,h]]]);center=world([0,0,h/3],f)
            for i,ids in enumerate([[0,1,4,3],[1,2,5,4],[2,0,3,5],[0,2,1],[3,4,5]]):
                pts=vs[ids];mid=pts.mean(0);n=unit(np.cross(pts[1]-pts[0],pts[2]-pts[0]));n*=(-1 if n@(center-mid)>0 else 1);o.stage('face'+str(i),type='refract',polygon=pts,f=frame(mid,normal=n,basis=pts[1]-pts[0]),w=max(w,p['height_mm']),h=max(h,p['height_mm']),face='prism',coating=p.get('coating', p.get('smm_coating')))
            cpt=vs.mean(0);rb=float(np.max(np.linalg.norm(vs-cpt,axis=1)))+1e-2
            o._bs=(float(cpt[0]),float(cpt[1]),float(cpt[2]),rb,rb*rb)
            o._prism=tuple((float(st['f']['p'][0]),float(st['f']['p'][1]),float(st['f']['p'][2]),float(st['f']['n'][0]),float(st['f']['n'][1]),float(st['f']['n'][2]),st,st['f']['n'])for st in o.stages)
        elif typ=='ideal_group':
            a=o.stage('A',type='block');b=o.stage('B',type='block',f=frame(world([0,0,p['length_mm']],f),c['rotation']),w=p['width_mm']*abs(p['mx']),h=p['height_mm']*abs(p['my']));a.update(exit=b['f'],outw=b['w'],outh=b['h'],mx=p['mx'],my=p['my'])
            cpt=world([0.,0.,.5*p['length_mm']],f);rb=math.sqrt((.5*max(a['w'],b['w']))**2+(.5*max(a['h'],b['h']))**2+(.5*p['length_mm'])**2)+1e-2
            o._bs=(float(cpt[0]),float(cpt[1]),float(cpt[2]),rb,rb*rb)
        else:
            if typ in ('mirror','splitter'):
                a=p['diameter_mm']/2 if p['shape']=='circle'else p['width_mm']/2;b=p['diameter_mm']/2 if p['shape']=='circle'else p['height_mm']/2
                qmax=a*a if p['profile']=='cylinder_u'else b*b if p['profile']=='cylinder_v'else a*a if p['shape']=='circle'else a*a+b*b
                if not all(math.isfinite(v)and abs(v)<=1e6 for v in bounds(qmax,p['radius_mm'],p['conic'],coeff(p))):raise ValueError('Mirror shape not real in aperture')
            stage_type=dict(mirror='mirror',grating='grating',detector='detector',thin_lens='lens',mla='lenslet',diffuser='diffuser',fp='fp',jones='jones').get(typ,'aperture');circle=p.get('shape')=='circle'if typ in('mirror','splitter','diffuser','fp','detector','jones')else typ=='thin_lens'
            zc_m=tuple(p.get('zernike_coeff_mm',()))if typ in ('mirror','splitter') else()
            gs_m=p.get('grid_sag')if typ in ('mirror','splitter') else None
            zrad_m=float(p.get('zernike_radius_mm',0.5*(p['diameter_mm']if p.get('shape')=='circle'else max(p.get('width_mm',25.),p.get('height_mm',25.)))))if typ in ('mirror','splitter') else 0.
            zidx_m=p.get('zernike_indexing','fringe')if typ in ('mirror','splitter') else'fringe'
            a=o.stage(type=stage_type,circle=circle,radius=p.get('radius_mm',0),conic=p.get('conic',0),asphere=coeff(p),profile=p.get('profile','sphere'),blocked=typ=='block',stop=p if typ=='stop'else None,zernike_coeff_mm=zc_m,zernike_radius_mm=zrad_m,zernike_indexing=zidx_m,grid_sag=gs_m)
            if circle and typ in('mirror','splitter','diffuser','fp','jones'):a['w']=a['h']=p['diameter_mm']
            if typ=='block'and p['shape']=='circle':a.update(circle=True,w=p['width_mm'],h=p['width_mm'])
            if typ=='mla':a.update(w=p['pitch_mm']*p['count_x'],h=p['pitch_mm']*p['count_y'])
            if typ=='grating':a['figure']=dict(mode=p['surface_mode'],coefficient_nm=p['surface_coefficient_nm'])
            hw=.5*a['w'];hh=.5*a['h'];is_circ=bool(a.get('circle'));sf=a['f']
            if typ in ('mirror','splitter') and(p['radius_mm']or any(coeff(p))or zc_m or gs_m is not None):
                from .surface_primitives import freeform_sag_bounds
                qm=hw*hw if is_circ else hw*hw+hh*hh;zlo,zhi=(freeform_sag_bounds(hw,hh,p['radius_mm'],p['conic'],coeff(p),p.get('profile','sphere'),zc_m,zrad_m,zidx_m,gs_m)if(zc_m or gs_m is not None)else bounds(qm,p['radius_mm'],p['conic'],coeff(p)));zc=.5*(zlo+zhi);hz=.5*(zhi-zlo);cpt=world([0.,0.,zc],f);rb=math.sqrt(qm+hz*hz)+1e-2
                o._bs=(float(cpt[0]),float(cpt[1]),float(cpt[2]),rb,rb*rb)
            elif typ=='grating'and (p['surface_mode']!='flat' or abs(float(p.get('radius_mm',0.0)))>1e-12):
                if abs(float(p.get('radius_mm',0.0)))>1e-12:
                    qm=hw*hw+hh*hh;zlo,zhi=bounds(qm,float(p['radius_mm']),float(p.get('conic',0.0)),());zc=.5*(zlo+zhi);hz=.5*(zhi-zlo);cpt=world([0.,0.,zc],f);rb=math.sqrt(qm+hz*hz)+1e-2
                    o._bs=(float(cpt[0]),float(cpt[1]),float(cpt[2]),rb,rb*rb)
                else:
                    hz=2.*abs(p['surface_coefficient_nm'])*1e-6;rb=math.sqrt(hw*hw+hh*hh+hz*hz)+1e-2
                    o._bs=(float(sf['p'][0]),float(sf['p'][1]),float(sf['p'][2]),rb,rb*rb)
            else:
                rb=(hw if is_circ else math.hypot(hw,hh))+1e-2
                o._bs=(float(sf['p'][0]),float(sf['p'][1]),float(sf['p'][2]),rb,rb*rb)
                o._plane=(float(sf['p'][0]),float(sf['p'][1]),float(sf['p'][2]),float(sf['n'][0]),float(sf['n'][1]),float(sf['n'][2]),float(sf['u'][0]),float(sf['u'][1]),float(sf['u'][2]),float(sf['v'][0]),float(sf['v'][1]),float(sf['v'][2]),is_circ,hw*hw+EPS,hw+EPS,hh+EPS,a,sf['n'])
        stages.extend(o.stages);objects.append(o);components.append(dict(id=o.id,name=c['name'],type=typ,stageIds=[v['id']for v in o.stages],position=c['position'],rotation=c['rotation'],basePosition=[0,0,0],model='prescription'if o.solid else'functional'))
    return dict(scene=scene,objects=objects,by_id={o.id:o for o in objects},stages=stages,components=components,source=s['position'],c=dict(route=scene['id'],lambda_nm=s['lambda_nm']))

def littrow(raw,ident):
    if isinstance(raw,dict)and raw.get('schema')in('ope-optical-model-v1','ope-optical-project-v1'):
        from .optical_model import solve_littrow
        return solve_littrow(raw,ident)
    scene=normalize(raw);c=next((c for c in scene['components']if c['id']==ident and c['type']=='grating'),None)
    if c is None:raise ValueError('Select a reflection grating')
    if c['params']['grating_mode']!='reflection':raise ValueError('Littrow applies to a reflection grating')
    k=frame([0,0,0],scene['source']['rotation'])['n'];g_raw=frame(c['position'],c['rotation'])['v']
    g_proj=g_raw-k*float(k@g_raw)
    if np.linalg.norm(g_proj)<=1e-9:
        fallback=np.array([0.,1.,0.])if abs(k[1])<.9 else np.array([1.,0.,0.])
        g_proj=fallback-k*float(k@fallback)
    g=unit(g_proj)
    s=-c['params']['order']*scene['source']['lambda_nm']*1e-6*c['params']['grooves_mm']/(2*scene['settings']['ambient_index'])
    if abs(s)>=1:raise ValueError('No Littrow solution')
    u=k*s+unit(np.cross(k,g))*math.sqrt(1-s*s);n=unit(np.cross(u,g))
    return dict(component_id=ident,rotation=euler_xyz(np.column_stack((u,g,n))))
