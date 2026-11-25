"""Connected-peak widths and fixed-geometry detector wavelength sweeps."""
import math
from .scene import compile_scene
from .dispersion import refractive_index as index
from .nonsequential import source_rays,trace

def fwhm(points,key='output'):
    if len(points)<3:return dict(value=None,reason='采样不足')
    ys=[p[key]for p in points];peak=max(range(len(ys)),key=ys.__getitem__)
    if ys[peak]<=0:return dict(value=None,reason='没有接收信号')
    half=ys[peak]/2;l=r=peak
    while l>0 and ys[l]>=half:l-=1
    while r<len(ys)-1 and ys[r]>=half:r+=1
    if(l==0 and ys[l]>=half)or(r==len(ys)-1 and ys[r]>=half):return dict(value=None,reason='扫描窗口不足，请增大范围')
    def interp(i,j):return points[i]['delta_pm']+(half-ys[i])/(ys[j]-ys[i])*(points[j]['delta_pm']-points[i]['delta_pm'])
    left=interp(l,l+1);right=interp(r-1,r);value=right-left;step=abs(points[1]['delta_pm']-points[0]['delta_pm'])
    if value<4*step:return dict(value=None,reason='峰宽不足4个波长步长，请缩小扫描跨度或增加扫描点数',sampled_estimate_pm=value)
    return dict(value=value,left=left,right=right,reason='当前响应中央连通峰FWHM；不代表实测线宽')

def measure(points,width):
    step=points[1]['delta_pm']-points[0]['delta_pm'];sigma=width/2.354820045
    if not sigma:return dict(points=[dict(p,measured=p['output'])for p in points],fwhm=dict(fwhm(points),reason='理想零宽仪器响应下的数值谱宽'),instrument_fwhm_pm=0,resolved=True)
    radius=math.ceil(5*sigma/step)
    if radius>2500:raise ValueError('Instrument width too large relative to scan step')
    kernel=[math.exp(-.5*((i-radius)*step/sigma)**2)for i in range(2*radius+1)];norm=sum(kernel);kernel=[v/norm for v in kernel];out=[dict(delta_pm=points[0]['delta_pm']+(i-radius)*step,measured=0.)for i in range(len(points)+2*radius)]
    for j,p in enumerate(points):
        for i,k in enumerate(kernel):out[j+i]['measured']+=p['output']*k
    resolved=width>=4*step;fw=fwhm(out,'measured')
    if not resolved:fw.update(sampled_estimate_pm=fw['value'],value=None,reason='仪器响应不足4个波长步长，请缩小扫描范围或加密采样')
    else:fw['reason']='输出谱与假定Gaussian仪器响应卷积的中央峰FWHM'
    return dict(points=out,fwhm=fw,instrument_fwhm_pm=width,resolved=resolved,step_pm=step,edge_truncated=points[0]['output']>1e-3*max(p['output']for p in points)or points[-1]['output']>1e-3*max(p['output']for p in points))

def scan_document(raw,detector_id=None,*,cancelled=lambda:False,progress=None):
    model=compile_scene(raw);scene=model['scene'];a=scene['analysis'];s=scene['source'];dets=[o.id for o in model['objects']if o.type=='detector'];ident=detector_id or a['detector_id']or(dets[0]if dets else'')
    if ident not in dets:raise ValueError('Select enabled scan detector')
    a['detector_id']=ident;lo=s['lambda_nm']-a['scan_span_pm']/1000;hi=s['lambda_nm']+a['scan_span_pm']/1000
    if lo<100 or hi>10000:raise ValueError('Scan wavelength outside supported interval')
    for o in model['objects']:
        if o.solid:index(o.params['material'],lo,o.params['index']);index(o.params['material'],hi,o.params['index'])
    points=[]
    for i in range(a['scan_samples']):
        if cancelled():raise InterruptedError('Cancelled')
        delta=(2*i/(a['scan_samples']-1)-1)*a['scan_span_pm'];lam=s['lambda_nm']+delta/1000;inputs=source_rays(model,fixed_lambda_nm=lam,samples_x=a['scan_samples_x'],samples_y=a['scan_samples_y']);result=trace(model,inputs,capture=False,cancelled=cancelled);launched=result['budget']['launched']
        if not launched>0 or not math.isfinite(launched):raise ValueError('Invalid launched weight')
        acceptance=sum(h['weight']for h in result['detectorHits']if h['detector_id']==ident)/launched;value=math.exp(-4*math.log(2)*(delta/s['spectrum_fwhm_pm'])**2)if s['spectrum_fwhm_pm']>0 else float(abs(delta)<1e-10)
        points.append(dict(delta_pm=delta,input=value,acceptance=acceptance,output=value*acceptance))
        if progress:progress(i+1,a['scan_samples'])
    return dict(schema='ope-scan-v1',protocol='ope-api-v1',version='0.9.1',scene=scene,scan=dict(points=points,fwhm=fwhm(points),measurement=measure(points,a['instrument_fwhm_pm']),detector_id=ident,spatial_samples=len(inputs),wavelength_samples=a['scan_samples'],scope='Fixed geometry; nearest physical intersections; explicit functional response; no general coherent diffraction.'))
