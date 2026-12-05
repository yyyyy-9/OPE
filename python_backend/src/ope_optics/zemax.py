"""Optional local ZOS-API transport; numerical core remains independent of Zemax."""
from pathlib import Path
import copy
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import tempfile
import numpy as np
from .interchange import validate,decimal,vertices,to_ope

DEFAULT_INSTALL=Path(os.environ.get('OPE_ZEMAX_HOME',r'C:\Program Files\ANSYS Inc\v252\Zemax OpticStudio'))
COMPILER=Path(os.environ.get('OPE_CSC',r'C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe'))


def _cb_num(row, short_key, long_key):
    if short_key in row and row[short_key] is not None:
        return float(row[short_key])
    if long_key in row and row[long_key] is not None:
        return float(row[long_key])
    return 0.0


def _check_coordinate_breaks(expected_cbs, actual_cbs):
    if len(expected_cbs) != len(actual_cbs):
        raise ValueError('Coordinate breaks changed on readback')
    for a, b in zip(expected_cbs, actual_cbs):
        if a.get('native_surface') != b.get('native_surface') or a.get('id') != b.get('id') or int(a.get('order', 0)) != int(b.get('order', 0)):
            raise ValueError('Coordinate breaks changed on readback')
        for sk, lk in (('dx', 'decenter_x_mm'), ('dy', 'decenter_y_mm'), ('rx', 'tilt_x_deg'), ('ry', 'tilt_y_deg'), ('rz', 'tilt_z_deg'), ('thickness_mm', 'thickness_mm')):
            av, bv = _cb_num(a, sk, lk), _cb_num(b, sk, lk)
            if abs(av - bv) > 1e-11 * max(1.0, abs(av)):
                raise ValueError('Coordinate breaks changed on readback')


def _check_ignored_rows(expected_rows, readback, *, anchored):
    actual_rows = readback['metadata'].get('ignored_surfaces', [])
    if len(expected_rows) != len(actual_rows):
        raise ValueError('Disabled native surface count changed')
    _cb_alias = {'dx': 'decenter_x_mm', 'dy': 'decenter_y_mm', 'rx': 'tilt_x_deg', 'ry': 'tilt_y_deg', 'rz': 'tilt_z_deg',
                 'decenter_x_mm': 'dx', 'decenter_y_mm': 'dy', 'tilt_x_deg': 'rx', 'tilt_y_deg': 'ry', 'tilt_z_deg': 'rz'}
    for expected, actual in zip(expected_rows, actual_rows):
        for key, value in expected.items():
            if anchored and key == 'before_id':
                successor = next((r['id'] for r in readback['rows']
                                  if r.get('native_surface', -1) > actual['native_surface']), None)
                if successor != value:
                    raise ValueError(f'Disabled surface {expected["id"]} changed position relative to {value}')
            elif anchored and key == 'native_surface':
                continue  # Generated coordinate breaks can change ordinal numbers.
            else:
                act_key = key if key in actual else _cb_alias.get(key)
                if act_key is None or act_key not in actual:
                    if key == 'coating' and not value:
                        continue
                    raise ValueError(f'Disabled surface {expected["id"]} changed {key} on readback')
                av_raw = actual[act_key]
                if isinstance(value, (int, float)) and not isinstance(value, bool) and isinstance(av_raw, (int, float)) and not isinstance(av_raw, bool):
                    if abs(float(value) - float(av_raw)) > 1e-11 * max(1.0, abs(float(value))):
                        raise ValueError(f'Disabled surface {expected["id"]} changed {key} on readback')
                elif av_raw != value:
                    raise ValueError(f'Disabled surface {expected["id"]} changed {key} on readback')


def check_build(expected,actual):
    """Check the saved/reopened file, not just successful API calls."""
    if len(expected['rows'])!=len(actual['rows']):raise ValueError('Native row count changed')
    if len(expected['wavelengths_nm'])!=len(actual['wavelengths_nm']) or any(abs(float(a)-float(b))>1e-8 for a,b in zip(expected['wavelengths_nm'],actual['wavelengths_nm'])):
        raise ValueError('Native wavelengths changed')
    from .exchange_coatings import format_ope_coating_to_zmx
    for i,(a,b) in enumerate(zip(expected['rows'],actual['rows'])):
        if a['id']!=b['id']:raise ValueError('Native surface identity changed at '+str(i))
        ca, cb = ((format_ope_coating_to_zmx(row.get('coating')) or '').upper() for row in (a, b))
        if ca != cb:
            raise ValueError(f'Coating name changed at {a["id"]}: {ca!r} -> {cb!r}')
        if a['role']!=b['role']:
            equal_plane = ({a['role'],b['role']}=={'refract','reference'} and i>0
                    and float(a['radius_mm'])==0 and all(float(x)==float(y) for x,y in zip(a['indices_after'], expected['rows'][i-1]['indices_after'])))
            if not equal_plane:raise ValueError('Native surface role changed at '+a['id'])
        for key in ('parity','virtual_propagation'):
            if key in a and a[key]!=b.get(key,1 if key=='parity' else False):
                raise ValueError(f'Native {key} changed at {a["id"]}')
        for key in ('radius_mm','conic','thickness_mm','semi_diameter_mm'):
            if key=='semi_diameter_mm' and i==0:continue
            if key=='thickness_mm' and (a.get('position_mm') is not None or b.get('position_mm') is not None):continue
            if a[key] is None or b[key] is None:
                if a[key]!=b[key]:raise ValueError('Conjugate type changed')
                continue
            av,bv=float(a[key]),float(b[key])
            if abs(av-bv)>3e-12*max(1,abs(av)):raise ValueError(f'Native {key} mismatch at {i}')
        if i>0 and a.get('position_mm') is not None and b.get('position_mm') is not None:
            from .models import rotation_xyz
            r1a=rotation_xyz(expected['rows'][1]['rotation_deg']) if expected['rows'][1].get('rotation_deg') is not None else np.eye(3)
            r1b=rotation_xyz(actual['rows'][1]['rotation_deg']) if actual['rows'][1].get('rotation_deg') is not None else np.eye(3)
            pa=(np.asarray(a['position_mm'],float)-np.asarray(expected['rows'][1]['position_mm'],float))@r1a
            pb=(np.asarray(b['position_mm'],float)-np.asarray(actual['rows'][1]['position_mm'],float))@r1b
            if np.max(abs(pa-pb))>3e-10:raise ValueError(f'Native 3D position mismatch at {i}')
        if a.get('rotation_deg') is not None and b.get('rotation_deg') is not None:
            from .models import rotation_xyz
            r1a=rotation_xyz(expected['rows'][1]['rotation_deg']) if expected['rows'][1].get('rotation_deg') is not None else np.eye(3)
            r1b=rotation_xyz(actual['rows'][1]['rotation_deg']) if actual['rows'][1].get('rotation_deg') is not None else np.eye(3)
            if np.max(abs(r1a.T@rotation_xyz(a['rotation_deg'])-r1b.T@rotation_xyz(b['rotation_deg'])))>3e-10:raise ValueError(f'Native 3D rotation mismatch at {i}')
        for av,bv in zip(a['indices_after'],b['indices_after']):
            if abs(float(av)-float(bv))>3e-12:raise ValueError('Native material index mismatch at '+str(i))
        aa={t['power']:float(t['value']) for t in a['even_coefficients']}
        bb={t['power']:float(t['value']) for t in b['even_coefficients']}
        for p in set(aa)|set(bb):
            av,bv=aa.get(p,0.),bb.get(p,0.)
            if abs(av-bv)>3e-14*max(1e-300,abs(av)):raise ValueError('Native asphere mismatch at '+str(i))
        if i>0:
            if a['aperture']['shape']!=b['aperture']['shape']:raise ValueError(f'Aperture type changed at {a["id"]}: {a["aperture"]["shape"]} -> {b["aperture"]["shape"]}')
            if a['aperture']['shape']!='unbounded':
                for key in ('width_mm','height_mm','inner_mm'):
                    if abs(float(a['aperture'][key])-float(b['aperture'][key]))>3e-11:raise ValueError('Aperture dimensions changed')
    for key in ('stop_id','aperture_type','field_type','ray_aiming','robust_ray_aiming'):
        if expected['configuration'][key]!=actual['configuration'][key]:raise ValueError('Native configuration changed: '+key)
    if expected['configuration'].get('field_normalization','Radial')!=actual['configuration'].get('field_normalization','Radial'):
        raise ValueError('Native field normalization changed')
    meta, saved = expected['metadata'], actual['metadata']
    for key in ('afocal_image_space','native_primary_wavelength_index','native_reference_opd','adjust_index_to_environment'):
        if key in meta and meta[key]!=saved.get(key):
            raise ValueError('Native system setting changed: '+key)
    weights=meta.get('wavelength_weights',meta.get('native_wavelength_weights'))
    delivered_weights=saved.get('native_wavelength_weights',saved.get('wavelength_weights'))
    if weights is not None and (delivered_weights is None or len(delivered_weights)!=len(weights) or not np.allclose(np.asarray(weights,float),np.asarray(delivered_weights,float),rtol=0,atol=1e-12)):
        raise ValueError('Native wavelength weights changed')
    if meta.get('use_native_layout'):
        if meta['global_reference_surface']!=saved.get('global_reference_surface') or any(a['native_surface']!=b['native_surface'] for a,b in zip(expected['rows'],actual['rows'])):
            raise ValueError('Native surface numbering or global reference changed')
        _check_ignored_rows(meta['ignored_surfaces'], actual, anchored=False)
        _check_coordinate_breaks(meta['coordinate_breaks'], saved['coordinate_breaks'])
    elif meta.get('ignored_row_anchors'):
        _check_ignored_rows(meta['ignored_row_anchors'], actual, anchored=True)
    if abs(float(expected['configuration']['aperture_value'])-float(actual['configuration']['aperture_value']))>3e-11:
        raise ValueError('Native system aperture value changed')
    for key in ('x','y','weight'):
        if len(expected['configuration']['fields'])!=len(actual['configuration']['fields']):raise ValueError('Native fields changed')
        for a,b in zip(expected['configuration']['fields'],actual['configuration']['fields']):
            if abs(float(a[key])-float(b[key]))>1e-12:raise ValueError('Native field value changed')


def run_native(operation,model_path,*,exchange=None,samples=None,fixed_pupil=None,config=None,install=DEFAULT_INSTALL,cache=None,timeout=180):
    """One standalone instance; source models are copied before opening; only a checked output is delivered."""
    if os.name!='nt':raise ValueError('Native ZOS-API adapter currently requires Windows; JSON/OPE conversion is portable')
    if operation not in ('build','extract'):raise ValueError('Unsupported native operation')
    from .exchange_coatings import (
        decode_coating_provenance, encode_coating_provenance,
        strip_provenance_notes, verify_coating_provenance,
    )
    from .exchange_publish import prepare_zmx_export, staged_file
    from .zmx_agf import read_zmx_note_lines, replace_zmx_note_lines
    prepared = prepare_zmx_export(exchange) if operation == 'build' else None
    install=Path(install);model_path=Path(model_path).resolve()
    cache=Path(cache or Path.cwd()/'artifacts/zemax_bridge').resolve();cache.mkdir(parents=True,exist_ok=True)
    src=Path(__file__).with_name('zemax_bridge.cs')
    refs=[install/name for name in ('ZOSAPI.dll','ZOSAPI_Interfaces.dll','ZOSAPI_NetHelper.dll')]
    for file in [src,COMPILER,*refs]:
        if not file.is_file():raise FileNotFoundError(file)
    identity=hashlib.sha256(src.read_bytes()+str(install).encode()+b''.join(str(f.stat().st_mtime_ns).encode() for f in refs)).hexdigest()[:16]
    exe=cache/('bridge-'+identity+'.exe')
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
    if not exe.is_file():
        cmd=[str(COMPILER),'/nologo','/target:exe','/platform:x64','/out:'+str(exe),'/reference:System.Web.Extensions.dll']
        cmd+=['/reference:'+str(r) for r in refs]+[str(src)]
        p=subprocess.run(cmd,capture_output=True,creationflags=flags,timeout=60)
        if p.returncode:raise RuntimeError((p.stdout+p.stderr).decode('utf-8',errors='replace'))
    with tempfile.TemporaryDirectory(prefix='job-',dir=cache,ignore_cleanup_errors=True) as work:
        folder=Path(work);local_model=folder/model_path.name
        if not folder.resolve().is_relative_to(cache):raise RuntimeError('Unexpected native work directory')
        if operation=='extract':shutil.copy2(model_path,local_model)
        req=dict(operation=operation,model_path=str(local_model))
        export_notes = []
        prov_notes = []
        if prepared is not None:
            expected = prepared.prescription
            req_ex=copy.deepcopy(expected)
            prov_notes = encode_coating_provenance(prepared.coating_transfer)
            export_notes = strip_provenance_notes(expected.get('metadata', {}).get('native_notes')) + prov_notes
            if export_notes:
                req_ex.setdefault('metadata',{})['ope_export_notes']=export_notes
            req['exchange']=req_ex
        if samples is not None:req['samples']=samples
        if fixed_pupil is not None:req['fixed_pupil']=fixed_pupil
        if config is not None:req['config']=int(config)
        (folder/'request.json').write_text(json.dumps(req,ensure_ascii=True,allow_nan=False),encoding='utf-8',newline='\n')
        stdio_path = Path(tempfile.gettempdir()) / f'ope_zos_stdio_{os.getpid()}.log'
        rc = 1
        for attempt in range(2):
            with stdio_path.open('wb') as log_f:
                proc = subprocess.Popen(
                    [str(exe), str(install), str(folder)],
                    stdin=subprocess.DEVNULL, stdout=log_f, stderr=subprocess.STDOUT, creationflags=flags,
                )
                try:
                    rc = proc.wait(timeout=timeout)
                    break
                except subprocess.TimeoutExpired:
                    subprocess.run(['taskkill', '/F', '/T', '/PID', str(proc.pid)], capture_output=True, creationflags=flags)
                    proc.kill()
                    if attempt == 1:
                        raise TimeoutError(f'Native ZOS-API bridge timed out after {timeout}s') from None
        log = stdio_path.read_bytes().decode('utf-8', errors='replace')
        try:
            stdio_path.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            (cache/'last_run.log').write_text(log,encoding='utf-8',newline='\n')
        except OSError:
            pass
        if rc:raise RuntimeError(log)
        if prepared is not None and export_notes and local_model.suffix.lower() == '.zmx':
            if read_zmx_note_lines(local_model) != export_notes:
                replace_zmx_note_lines(local_model, export_notes)
        actual=validate(json.loads((folder/'exchange.json').read_text(encoding='utf-8')))
        if local_model.is_file() and local_model.suffix.lower() == '.zmx':
            disk_notes = read_zmx_note_lines(local_model)
            if disk_notes:
                actual.setdefault('metadata', {})['native_notes'] = disk_notes
        prov_map=decode_coating_provenance((actual.get('metadata') or {}).get('native_notes') or [])
        if prov_map:
            actual.setdefault('metadata',{})['upstream_coating_provenance']=prov_map
        if prepared is not None:
            check_build(expected,actual)
            verify_coating_provenance(prov_notes, actual)
            with staged_file(model_path) as stage:
                shutil.copy2(local_model,stage)
        result=dict(exchange=actual,connection=json.loads((folder/'connection.json').read_text()),
                    adapter_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),saved_model_reopen_checked=prepared is not None)
        if samples is not None:
            result['sources']=np.genfromtxt(folder/'sources.csv',delimiter=',',names=True)
            result['native']=np.genfromtxt(folder/'rays.csv',delimiter=',',names=True).reshape(len(actual['rows'])-1,len(samples))
            result['native_opd']=np.atleast_1d(np.genfromtxt(folder/'wavefront.csv',delimiter=',',names=True))
            if fixed_pupil is not None:result['aiming']=json.loads((folder/'aiming.json').read_text(encoding='utf-8'))
        return result


def normalized_samples(exchange,grid=9,fraction=.95,rim=16):
    if type(grid) is not int or grid<3 or grid%2!=1 or grid>65:raise ValueError('Odd sample grid in 3..65 required')
    if not 0<fraction<=1 or type(rim) is not int or rim<0 or rim>512:raise ValueError('Invalid pupil fraction/rim count')
    fs=exchange['configuration']['fields'];xy=np.array([[float(f['x']),float(f['y'])] for f in fs])
    normal=exchange['configuration'].get('field_normalization','Radial')
    scale=np.maximum(np.max(abs(xy),axis=0),1e-30) if normal=='Rectangular' else max(float(np.max(np.linalg.norm(xy,axis=1))),1e-30)
    fields=xy/scale
    points=[(0.,0.,'chief')]
    for x in np.linspace(-fraction,fraction,grid):
        for y in np.linspace(-fraction,fraction,grid):
            if x*x+y*y<=fraction*fraction+1e-14 and x*x+y*y>1e-20:points.append((float(x),float(y),'grid'))
    for k in range(rim):
        a=2*math.pi*k/rim;points.append((.999999*math.cos(a),.999999*math.sin(a),'rim'))
    return [dict(id=i,field=field,hx=float(hx),hy=float(hy),px=x,py=y,group=group)
            for i,(field,hx,hy,x,y,group) in enumerate((field,*f,x,y,g) for field,f in enumerate(fields) for x,y,g in points)]


def common_reference_opd(exchange,samples,native,traced,wave_index=0):
    """Shared actual rays + native chief/exit-pupil reference; exact sphere intersections.

    This compares OPD conventions, not independent aiming or a uniform exit-pupil integral.
    """
    from .models import rotation_xyz
    meta=exchange['metadata'];distance=meta.get('native_exit_pupil_position_from_image_mm')
    if meta.get('native_reference_opd')!='ExitPupil' or distance is None or abs(distance)>1e9 or abs(distance)<1e-9:
        return dict(status='REFERENCE_NOT_SUPPORTED',reference=meta.get('native_reference_opd')),None
    image=native['native'][-1];waves=native['native_opd'];ni=float(exchange['rows'][-1]['indices_after'][wave_index]);lam=float(exchange['wavelengths_nm'][wave_index])
    img_row=exchange['rows'][-1]
    pos_img=np.asarray(img_row['position_mm'],float) if img_row.get('position_mm') is not None else np.array([0.,0.,float(vertices(exchange)[-1])])
    rot_img=rotation_xyz(img_row['rotation_deg']) if img_row.get('rotation_deg') is not None else np.eye(3)
    parity_img=int(img_row.get('parity',1))
    afocal=bool(meta.get('afocal_image_space',False))
    opd=np.full(len(samples),np.nan);out=[]
    for field in sorted({r['field'] for r in samples}):
        ids=np.array([r['id'] for r in samples if r['field']==field]);chief=next(r['id'] for r in samples if r['field']==field and r['group']=='chief')
        center=pos_img+np.array([image[chief]['x_mm'],image[chief]['y_mm'],image[chief]['z_local_mm']])@rot_img.T
        d_pupil=parity_img*distance/float(image[chief]['N'])
        if afocal:
            delta=traced.position_mm[ids]-center
            proj=np.sum(delta*traced.direction[chief],axis=1)
            denom=np.sum(traced.direction[ids]*traced.direction[chief],axis=1)
            common=traced.valid[ids]&(waves['error'][ids]==0)&(waves['vignette'][ids]==0)&(abs(denom)>1e-12)
            t=np.where(common,(d_pupil-proj)/np.where(abs(denom)>1e-12,denom,1.),0.)
            radius=None
        else:
            radius=abs(d_pupil)
            delta=traced.position_mm[ids]-center;b=np.sum(delta*traced.direction[ids],axis=1)
            q=np.sum(delta*delta,axis=1)-radius*radius;disc=b*b-q
            common=traced.valid[ids]&(waves['error'][ids]==0)&(waves['vignette'][ids]==0)&(disc>=0)
            t=-b+math.copysign(1.,d_pupil)*np.sqrt(np.maximum(disc,0.))
        phase=traced.opl_mm[ids]+ni*t
        piston=float(phase[np.flatnonzero(ids==chief)[0]])
        # OPE is ray-minus-chief; Zemax ExitPupil is chief-minus-ray.
        our=(phase-piston)*1e6;their=-waves['opd_waves'][ids]*lam
        opd[ids[common]]=our[common]
        difference=our[common]-their[common]
        area=np.array([samples[i]['group']!='rim' for i in ids])&common
        ours_area=our[area];native_area=their[area]
        local_dir=traced.direction[ids[common]]@rot_img
        coherent=lambda v:float(abs(np.mean(np.exp(2j*np.pi*v/lam)))**2) if len(v) else None
        native_image_samples = int(np.count_nonzero((image['error'][ids] == 0) & (image['vignette'][ids] == 0)))
        sample_status = 'COMPARED' if common.any() else ('NO_IMAGE_RAYS' if native_image_samples == 0 else 'NO_COMMON_OPD')
        out.append(dict(field=field,status=sample_status,native_image_samples=native_image_samples,common_valid=int(common.sum()),
            reference_center_mm=center.tolist() if common.any() else None,reference_radius_mm=radius if common.any() else None,
            max_difference_nm=float(np.max(abs(difference))) if len(difference) else None,
            area_grid_samples=int(area.sum()),
            native_max_axis_na=float(np.max(ni*np.hypot(image['L'][ids[common]],image['M'][ids[common]]))) if len(difference) else None,
            ope_max_axis_na=float(np.max(ni*np.hypot(local_dir[:,0],local_dir[:,1]))) if len(difference) else None,
            ope_rms_nm=float(np.std(ours_area)) if len(ours_area) else None,
            native_rms_nm=float(np.std(native_area)) if len(native_area) else None,
            ope_phase_strehl=coherent(ours_area),native_phase_strehl=coherent(native_area),
            strehl_definition='Equal-area normalized-pupil grid; scalar phase only, same pupil with zero OPD as denominator; rim probes excluded'))
    errors = [f['max_difference_nm'] for f in out if f['max_difference_nm'] is not None]
    maximum = max(errors, default=None)
    # A fully vignetted field has no image-space OPD to compare.
    passed = maximum is not None and maximum < 1e-3 and all(f['status'] != 'NO_COMMON_OPD' for f in out)
    reference = ('Afocal plane normal to the chief ray at the exit pupil' if afocal else
                 'Reference sphere centered on the native chief image point through the exit pupil')
    return dict(status='PASS' if passed else 'MISMATCH',max_difference_nm=maximum,fields=out,
        definition=reference+'; piston only, ray-minus-chief nm',
        sample_measure='Same native-requested pupil coordinates, not a uniform exit-pupil-area convergence test'),opd


def infinite_launch_references(position,direction,index):
    """Two distinct references in the first-surface vertex frame (z=0).

    ZOS-API OPDMode.None counts signed path from that plane: n*z/N.
    A tilted incident plane wave has eikonal n*d.r, required for OPD.
    Their per-ray difference is a known launch condition, not a fit to
    downstream native values. Neither definition changes Snell or geometry.
    """
    position=np.asarray(position,dtype=float);direction=np.asarray(direction,dtype=float)
    if position.shape!=direction.shape or position.ndim!=2 or position.shape[1]!=3:
        raise ValueError('Launch positions and directions must be Nx3')
    if not np.isfinite(position).all() or not np.isfinite(direction).all() or np.any(direction[:,2]<=0):
        raise ValueError('Finite forward launch states required')
    if not math.isfinite(index) or index<=0:raise ValueError('Positive refractive index required')
    return index*position[:,2]/direction[:,2],index*np.sum(position*direction,axis=1)


def compare(model_path,*,out,install=DEFAULT_INSTALL,grid=9,fraction=.95,rim=16,cache=None,reference=None,config=None,wave=1):
    """Same native-generated launch states through both native and independent OPE tracing."""
    from .models import Rays,rotation_xyz
    from .io import system_from_dict
    from .propagation import trace_sequential_system
    sel_idx=int(wave)-1
    if reference:
        ref=Path(reference);saved=json.loads(ref.read_text(encoding='utf-8'))
        for suffix,expected in saved['provenance']['result_files_sha256'].items():
            if hashlib.sha256(ref.with_suffix(suffix).read_bytes()).hexdigest()!=expected:raise ValueError('Stored native evidence hash mismatch: '+suffix)
        ex=validate(json.loads(ref.with_suffix('.exchange.json').read_text(encoding='utf-8')))
        config=saved.get('config',config)
        saved_wave=saved.get('wavelength_nm')
        if saved_wave is not None:
            waves=list(map(float,ex['wavelengths_nm']))
            sel_idx=next((i for i,w in enumerate(waves) if abs(w-float(saved_wave))<1e-6),sel_idx)
        grid,fraction,rim=(saved['sampling'][k] for k in ('grid','fraction','rim'))
        with np.load(ref.with_suffix('.npz'),allow_pickle=False) as z:
            native=dict(exchange=ex,native=z['native'].copy(),sources=z['sources'].copy(),native_opd=z['native_opd'].copy(),
                        adapter_sha256=saved['provenance']['adapter_sha256'],connection=dict(version=saved['provenance']['native_version']))
            samples=[dict(id=i,field=int(f),hx=float(h[0]),hy=float(h[1]),px=float(p[0]),py=float(p[1]),group=str(g))
                     for i,(f,h,p,g) in enumerate(zip(z['sample_field'],z['sample_hxy'],z['sample_pxy'],z['sample_group']))]
        model_name=saved['model_file'];model_sha=saved['provenance']['model_sha256']
    else:
        # Inspect the model first; do not infer its fields or stop from a case name.
        inspected=run_native('extract',model_path,config=config,install=install,cache=cache)
        ex=inspected['exchange'];samples=normalized_samples(ex,grid,fraction,rim)
        if not 0<=sel_idx<len(ex['wavelengths_nm']):raise ValueError('wave index out of range for model wavelengths')
        if wave!=1:samples=[{**r,'wave':int(wave)} for r in samples]
        native=run_native('extract',model_path,samples=samples,config=config,install=install,cache=cache)
        model_name=Path(model_path).name;model_sha=hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
    ex=native['exchange']
    src=np.atleast_1d(native['sources']);a=native['native']
    if not np.all(src['ok']==1):raise ValueError('Zemax could not generate every requested source ray')
    launch_loc=np.column_stack([src[k] for k in ('x_mm','y_mm','z_mm')]);dir_loc=np.column_stack([src[k] for k in ('L','M','N')])
    infinite=ex['rows'][0]['thickness_mm'] is None
    launch_z=None;initial_opl=np.zeros(len(src));geometric_initial_opl=np.zeros(len(src));phase_pistons={}
    row_ref=ex['rows'][1] if infinite else ex['rows'][0]
    row_rot_ref=ex['rows'][0] if (infinite and ex['rows'][0].get('rotation_deg') is not None) else row_ref
    pos_ref=np.asarray(row_ref['position_mm'],float) if row_ref.get('position_mm') is not None else np.zeros(3)
    rot_ref=rotation_xyz(row_rot_ref['rotation_deg']) if row_rot_ref.get('rotation_deg') is not None else np.eye(3)
    rot_s1=rotation_xyz(ex['rows'][1]['rotation_deg']) if ex['rows'][1].get('rotation_deg') is not None else np.eye(3)
    if infinite:
        # GetDirectFieldCoordinates returns infinite-object rays in the OBJECT
        # orientation frame anchored at S1's vertex. Launch upstream of first hit.
        if np.max(abs(src['z_mm']))>1e-9 or np.any(dir_loc[:,2]<=0):
            raise ValueError('Unexpected infinite-object launch frame; no guessed coordinate conversion')
        # Also account for any S1 vertex shift along global hits when S1 is tilted vs OBJECT.
        hit_s1_loc=np.column_stack([a[0][k] for k in ('x_mm','y_mm','z_local_mm')])
        hit_s1_ref=(hit_s1_loc@rot_s1.T)@rot_ref
        launch_z=float(min(0.,np.min(hit_s1_ref[:,2]))-1.)
        launch_loc=launch_loc+((launch_z-launch_loc[:,2])/dir_loc[:,2])[:,None]*dir_loc
        ni=float(ex['rows'][0]['indices_after'][sel_idx])
        geometric_initial_opl,initial_opl=infinite_launch_references(launch_loc,dir_loc,ni)
        for field in sorted({r['field'] for r in samples}):
            ids=np.array([r['id'] for r in samples if r['field']==field])
            chief=next(r['id'] for r in samples if r['field']==field and r['group']=='chief')
            if np.max(abs(dir_loc[ids]-dir_loc[chief]))>1e-12:raise ValueError('Infinite object is not a plane wave within this field')
            piston=float(a[0][chief]['opl_mm']-ni*np.dot(dir_loc[chief],hit_s1_ref[chief]))
            phase_pistons[str(field)]=piston
            initial_opl[ids]+=piston
    launch=pos_ref+launch_loc@rot_ref.T
    direction=dir_loc@rot_ref.T
    phase_to_path_offset=initial_opl-geometric_initial_opl
    sel_wave=float(ex['wavelengths_nm'][sel_idx])
    document=to_ope(ex,wavelength_nm=sel_wave,launch_z_mm=launch_z);system=system_from_dict(document)
    rays=Rays(launch,direction,pupil_xy_mm=np.array([[r['px'],r['py']] for r in samples]),opl_mm=initial_opl)
    traced=trace_sequential_system(system,rays,virtual_ids=document.get('virtual_surfaces',()),history=True,strict=False)
    per=[];zz=vertices(ex)
    for i,h in enumerate(traced.history):
        b=a[i];row=ex['rows'][i+1]
        pos_i=np.asarray(row['position_mm'],float) if row.get('position_mm') is not None else np.array([0.,0.,float(zz[i+1])])
        rot_i=rotation_xyz(row['rotation_deg']) if row.get('rotation_deg') is not None else np.eye(3)
        parity_i=int(row.get('parity',1))
        native_valid=(b['error']==0)&(b['vignette']==0);both=native_valid&h['valid']
        loc_xyz=np.column_stack([b['x_mm'],b['y_mm'],b['z_local_mm']])
        pos=pos_i+loc_xyz@rot_i.T
        d=parity_i*(np.column_stack([b[k] for k in ('L','M','N')])@rot_i.T)
        path_opl=h['opl_mm']-phase_to_path_offset
        per.append(dict(surface=i+1,id=h['id'],common_valid=int(both.sum()),acceptance_mismatches=int(np.count_nonzero(native_valid!=h['valid'])),
                        max_position_mm=None if not both.any() else float(np.max(abs(pos[both]-h['position_mm'][both]))),
                        max_direction=None if not both.any() else float(np.max(abs(d[both]-h['direction'][both]))),
                        max_opl_mm=None if not both.any() else float(np.max(abs(b['opl_mm'][both]-path_opl[both])))))
    result=dict(schema_version='ope-zemax-comparison-v1',model_file=model_name,wavelength_nm=sel_wave,config=config,
                source_rays=len(src),sampling=dict(grid=grid,fraction=fraction,rim=rim,measure='native normalized pupil requests; geometry comparison uses shared actual rays'),
                accepted=int(traced.valid.sum()),native_accepted=int(np.sum((a[-1]['error']==0)&(a[-1]['vignette']==0))),
                acceptance_mismatches=sum(p['acceptance_mismatches'] for p in per),
                max_position_mm=max(p['max_position_mm'] or 0 for p in per),max_direction=max(p['max_direction'] or 0 for p in per),
                max_opl_mm=max(p['max_opl_mm'] or 0 for p in per),surfaces=per,
                provenance=dict(model_sha256=model_sha,adapter_sha256=native['adapter_sha256'],
                    reruns_zemax=not bool(reference),rereads_pdf=False,
                    native_version=native['connection']['version'],opd_mode='None: native OPL in mm',python_backend='NumPy CPU float64',
                    infinite_object=infinite,computational_launch_z_mm=launch_z,input_phase_piston_mm_by_field=phase_pistons,
                    geometric_opl_reference='Signed path from first-surface vertex plane z=0; n*z/N at launch' if infinite else 'Finite object: zero launch OPL',
                    input_phase_policy='One plane-wave eikonal piston per field from native chief; no per-ray adjustment' if infinite else 'Finite object: zero launch OPL',
                    signed_reference_planes='Evaluated as virtual constraints without advancing physical propagation state'))
    result['status']='PASS' if result['acceptance_mismatches']==0 and result['max_position_mm']<1e-7 and result['max_direction']<1e-9 and result['max_opl_mm']<1e-7 else 'MISMATCH'
    wavefront,opd=common_reference_opd(ex,samples,native,traced,wave_index=sel_idx)
    result['opd_comparison']=wavefront
    if wavefront['status']=='MISMATCH':result['status']='MISMATCH'
    target=Path(out);target.parent.mkdir(parents=True,exist_ok=True)
    target.with_suffix('.exchange.json').write_text(json.dumps(ex,indent=2)+'\n',encoding='utf-8',newline='\n')
    target.with_suffix('.ope.json').write_text(json.dumps(document,indent=2)+'\n',encoding='utf-8',newline='\n')
    np.savez_compressed(target.with_suffix('.npz'),native=a,sources=src,native_opd=native['native_opd'],
        ope_opd_nm=np.array([]) if opd is None else opd,
        sample_field=np.array([r['field'] for r in samples]),sample_hxy=np.array([[r['hx'],r['hy']] for r in samples]),
        sample_pxy=np.array([[r['px'],r['py']] for r in samples]),sample_group=np.array([r['group'] for r in samples]),
        ope_positions=np.asarray([h['position_mm'] for h in traced.history]),ope_directions=np.asarray([h['direction'] for h in traced.history]),
        ope_opl=np.asarray([h['opl_mm']-phase_to_path_offset for h in traced.history]),
        ope_eikonal_mm=np.asarray([h['opl_mm'] for h in traced.history]),
        launch_path_opl_mm=geometric_initial_opl,launch_eikonal_mm=initial_opl,
        ope_valid=np.asarray([h['valid'] for h in traced.history]))
    result['provenance']['result_files_sha256']={s:hashlib.sha256(target.with_suffix(s).read_bytes()).hexdigest() for s in ('.npz','.exchange.json','.ope.json')}
    target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8',newline='\n')
    return result


def check_nsc_readback(expected_spec, readback):
    """Verify reopened OpticStudio NSC object table matches the compiled `ope-zmx-nsc-spec-v1` prescription."""
    exp_objs = expected_spec.get('objects') or []
    act_objs = (readback or {}).get('objects') or []
    if len(exp_objs) != len(act_objs):
        raise ValueError(f'Native NSC object count changed on reopen: expected {len(exp_objs)}, got {len(act_objs)}')
    for idx, (eo, ao) in enumerate(zip(exp_objs, act_objs), 1):
        ep = np.asarray(eo['position_mm'], dtype=float)
        ap = np.asarray(ao['position_mm'], dtype=float)
        if float(np.max(np.abs(ep - ap))) > 1e-6:
            raise ValueError(f'Native NSC position mismatch at object #{idx} ({eo["nsc_type"]}): {ep.tolist()} vs {ap.tolist()}')
        et = np.asarray(eo['tilt_xyz_deg'], dtype=float)
        at = np.asarray(ao['tilt_xyz_deg'], dtype=float)
        # Compare angle difference modulo 360 deg
        dt = np.abs(((et - at + 180.0) % 360.0) - 180.0)
        if float(np.max(dt)) > 1e-4:
            raise ValueError(f'Native NSC tilt mismatch at object #{idx} ({eo["nsc_type"]}): {et.tolist()} vs {at.tolist()}')
        exp_coats = eo.get('face_coatings') or {}
        act_faces = ao.get('faces') or []
        for k, expected_c in exp_coats.items():
            ec = str(expected_c or '').strip().upper()
            if not ec:
                continue
            matched_faces = [
                f for f in act_faces
                if k.lower() == 'all' or k.lower() in str(f.get('name') or '').lower()
            ]
            if not matched_faces:
                raise ValueError(f'Native NSC face {k!r} not found at object #{idx} ({eo["nsc_type"]})')
            for mf in matched_faces:
                ac = str(mf.get('coating') or '').strip().upper()
                if ac != ec:
                    raise ValueError(
                        f'Native NSC coating rejected or changed at object #{idx} ({eo["nsc_type"]} {mf.get("name")}): '
                        f'expected {ec!r}, got {ac!r}'
                    )


def run_native_nsc(
    nsc_spec,
    model_path,
    *,
    trace=False,
    zrd_summary=False,
    detector_csv_dir=None,
    install=DEFAULT_INSTALL,
    cache=None,
    timeout=300,
):
    """Build, reopen-verify, optionally trace, and atomically publish a native OpticStudio MODE NSC `.zmx`."""
    if os.name != 'nt':
        raise ValueError('Native ZOS-API NSC builder requires Windows with Ansys Zemax OpticStudio; use compile_ope_to_nsc_spec() for portable spec export')
    from .exchange_publish import staged_file

    install = Path(install)
    model_path = Path(model_path).resolve()
    cache = Path(cache or Path.cwd() / 'artifacts/zemax_bridge').resolve()
    cache.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).with_name('zemax_bridge.cs')
    refs = [install / name for name in ('ZOSAPI.dll', 'ZOSAPI_Interfaces.dll', 'ZOSAPI_NetHelper.dll')]
    for file in [src, COMPILER, *refs]:
        if not file.is_file():
            raise FileNotFoundError(file)
    identity = hashlib.sha256(
        src.read_bytes() + str(install).encode() + b''.join(str(f.stat().st_mtime_ns).encode() for f in refs)
    ).hexdigest()[:16]
    exe = cache / ('bridge-' + identity + '.exe')
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    if not exe.is_file():
        cmd = [str(COMPILER), '/nologo', '/target:exe', '/platform:x64', '/out:' + str(exe), '/reference:System.Web.Extensions.dll']
        cmd += ['/reference:' + str(r) for r in refs] + [str(src)]
        p = subprocess.run(cmd, capture_output=True, creationflags=flags, timeout=60)
        if p.returncode:
            raise RuntimeError((p.stdout + p.stderr).decode('utf-8', errors='replace'))

    with tempfile.TemporaryDirectory(prefix='nsc-', dir=cache, ignore_cleanup_errors=True) as work:
        folder = Path(work)
        local_model = folder / model_path.name
        req = dict(
            operation='build_nsc',
            model_path=str(local_model),
            nsc_spec=nsc_spec,
            trace_nsc=bool(trace or zrd_summary or detector_csv_dir is not None),
            zrd_summary=bool(zrd_summary),
            export_detector_csv=detector_csv_dir is not None,
        )
        (folder / 'request.json').write_text(json.dumps(req, ensure_ascii=True, allow_nan=False), encoding='utf-8', newline='\n')
        stdio_path = Path(tempfile.gettempdir()) / f'ope_zos_nsc_{os.getpid()}.log'
        rc = 1
        for attempt in range(2):
            with stdio_path.open('wb') as log_f:
                proc = subprocess.Popen(
                    [str(exe), str(install), str(folder)],
                    stdin=subprocess.DEVNULL, stdout=log_f, stderr=subprocess.STDOUT, creationflags=flags,
                )
                try:
                    rc = proc.wait(timeout=timeout)
                    break
                except subprocess.TimeoutExpired:
                    subprocess.run(['taskkill', '/F', '/T', '/PID', str(proc.pid)], capture_output=True, creationflags=flags)
                    proc.kill()
                    if attempt == 1:
                        raise TimeoutError(f'Native ZOS-API NSC bridge timed out after {timeout}s') from None
        log = stdio_path.read_bytes().decode('utf-8', errors='replace')
        try:
            stdio_path.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            (cache / 'last_nsc_run.log').write_text(log, encoding='utf-8', newline='\n')
        except OSError:
            pass
        if rc:
            raise RuntimeError(log)

        readback = json.loads((folder / 'nsc_readback.json').read_text(encoding='utf-8'))
        check_nsc_readback(nsc_spec, readback)

        with staged_file(model_path) as stage:
            shutil.copy2(local_model, stage)
        local_zda = local_model.with_suffix('.ZDA')
        if local_zda.is_file():
            shutil.copy2(local_zda, model_path.with_suffix('.ZDA'))

        if detector_csv_dir is not None:
            csv_dir = Path(detector_csv_dir).resolve()
            csv_dir.mkdir(parents=True, exist_ok=True)
            for csv_f in folder.glob('*.csv'):
                shutil.copy2(csv_f, csv_dir / csv_f.name)

        result = dict(
            connection=json.loads((folder / 'connection.json').read_text(encoding='utf-8')),
            adapter_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
            saved_model_reopen_checked=True,
            readback=readback,
        )
        if (folder / 'nsc_trace.json').is_file():
            tr = json.loads((folder / 'nsc_trace.json').read_text(encoding='utf-8'))
            result['ray_trace'] = dict(succeeded=tr['succeeded'], elapsed_s=tr['elapsed_s'])
            result['detectors'] = tr['detectors']
        if (folder / 'nsc_zrd_routes.json').is_file():
            result['zrd_routes'] = json.loads((folder / 'nsc_zrd_routes.json').read_text(encoding='utf-8'))
        return result
