"""Display meshes from the same finite surface definitions as the tracer.

Coordinates are global mm. Tessellation is only visual; it is never used for
intersection or OPD. Both 2D and 3D clients consume these evaluated vertices.
"""
import math
import numpy as np
from .scene import compile_scene,world,local,sag

def geometry(raw):
    model=compile_scene(raw);stages=[]
    for o in model['objects']:
        for s in o.stages:
            p=o.params;typ=o.type;f=s['f'];triangles=[];outlines=[];N=48
            def point(u,v):
                z=0.
                if typ in('lens','plate')and s['face']!='edge':z=sag(u,v,s['radius'],s['conic'],s['asphere'],s['profile'],s.get('zernike_coeff_mm',()),s.get('zernike_radius_mm',p['diameter_mm']/2),s.get('zernike_indexing','fringe'),s.get('grid_sag'))
                elif typ=='mirror':z=sag(u,v,p['radius_mm'],p['conic'],s['asphere'],p['profile'],s.get('zernike_coeff_mm',()),s.get('zernike_radius_mm',max(s['w'],s['h'])/2),s.get('zernike_indexing','fringe'),s.get('grid_sag'))
                elif typ=='grating':z=p['surface_coefficient_nm']*1e-6*((2*u/s['w'])**2+(-(2*v/s['h'])**2 if p['surface_mode']=='astigmatism'else 0))if p['surface_mode']!='flat'else 0.
                return world([u,v,z],f).tolist()
            def ring(w,h,shape,scale=1.):
                out=[]
                for phi in np.arange(N+1)*2*math.pi/N:
                    a=math.cos(phi);b=math.sin(phi)
                    if shape=='rectangle':v=max(abs(a),abs(b));a/=v;b/=v
                    out.append([w/2*a*scale,h/2*b*scale])
                return out
            if typ=='prism':
                vs=s['polygon'].tolist();outlines=[vs+[vs[0]]]
                for i in range(1,len(vs)-1):triangles.extend([vs[0],vs[i],vs[i+1]])
            elif typ in('lens','plate')and s['face']=='edge':
                a=p['diameter_mm']/2;front,back=o.stages[:2];rings=[]
                ring0=[];ring1=[]
                for phi in np.arange(N+1)*2*math.pi/N:
                    u=a*math.cos(phi);v=a*math.sin(phi)
                    zf=sag(u,v,front['radius'],front['conic'],front['asphere'],front['profile'])
                    ring0.append(world([u,v,zf],front['f']).tolist())
                    if getattr(o,'_wedged',False):
                        # Intersect barrel line world([u, v, z], o.f) with tilted rear surface
                        p_line=world([u,v,p['thickness_mm']],o.f);k_line=o.f['n']
                        den=float(k_line@back['f']['n'])
                        tz=float((back['f']['p']-p_line)@back['f']['n']/den)if abs(den)>1e-12 else 0.
                        for _ in range(6 if(back['radius']or back['asphere'])else 0):
                            ub,vb,zb=local(p_line+tz*k_line,back['f'])
                            sb=sag(ub,vb,back['radius'],back['conic'],back['asphere'],back['profile'])
                            tz-=(zb-sb)/den
                        ring1.append((p_line+tz*k_line).tolist())
                    else:
                        ring1.append(world([u,v,sag(u,v,back['radius'],back['conic'],back['asphere'],back['profile'])],back['f']).tolist())
                rings=[ring0,ring1];outlines=rings
                for j in range(N):triangles.extend([rings[0][j],rings[1][j],rings[1][j+1],rings[0][j],rings[1][j+1],rings[0][j+1]])
            else:
                shape='circle'if s.get('circle')else'rectangle';outer=ring(s['w'],s['h'],shape);inner=[[0.,0.]for _ in outer]
                if typ=='stop':
                    hole_shape=p['shape']if p['shape']in('rectangle','ellipse')else'circle';w=p['opening_width_mm']if hole_shape in('rectangle','ellipse')else p['opening_mm'];h=p['opening_height_mm']if hole_shape in('rectangle','ellipse')else w;inner=ring(w,h,hole_shape)
                outlines.append([point(*uv)for uv in outer])
                if typ=='stop':outlines.append([point(*uv)for uv in inner])
                previous=None
                for t in np.linspace(0,1,8):
                    current=[point(*(np.array(a)*(1-t)+np.array(b)*t))for a,b in zip(inner,outer)]
                    if previous is not None:
                        for j in range(N):triangles.extend([previous[j],current[j],current[j+1],previous[j],current[j+1],previous[j+1]])
                    previous=current
                if typ=='stop'and p['shape']=='annular':
                    disk=[point(*uv)for uv in ring(p['inner_mm'],p['inner_mm'],'circle')];center=point(0,0);outlines.append(disk)
                    for j in range(N):triangles.extend([center,disk[j],disk[j+1]])
            sections=None
            if typ in('lens','plate')and s['face']!='edge':
                axis=np.linspace(-p['diameter_mm']/2,p['diameter_mm']/2,65)
                sections=dict(XZ=[point(float(u),0.)for u in axis],YZ=[point(0.,float(v))for v in axis])
            stage={k:v for k,v in s.items()if k not in('f','polygon','exit')};stage['f']={k:v.tolist()for k,v in f.items()if k!='r'};stage['mesh']=dict(triangles_mm=triangles,outlines_mm=outlines,source='python-shared-surface-geometry',display_only=True)
            if sections:stage['mesh']['sections_mm']=sections
            stages.append(stage)
    return dict(source=model['source'],c=model['c'],scene=model['scene'],stages=stages,components=model['components'])
