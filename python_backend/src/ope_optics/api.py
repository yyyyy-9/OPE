"""One headless dispatcher for CLI, HTTP jobs and the TypeScript workbench."""
import copy,json,time,sys
from importlib.resources import files
import numpy as np
from . import __version__
from .execution import SCHEMA,request,digest,backend_fingerprint
from .scene import CATALOG,normalize,compile_scene

def jsonable(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,dict):return{k:jsonable(x)for k,x in v.items()}
    if isinstance(v,(list,tuple)):return[jsonable(x)for x in v]
    return v

def _model_examples():
    from .conventions import UNITS, INTERFACE_DEFAULTS
    from .scene import DEFAULTS
    from .optical_model import normalize

    def base(ident, name, mode):
        return dict(schema='ope-optical-model-v1', id=ident, name=name, units=copy.deepcopy(UNITS), mode=mode,
                    environment=dict(medium_id='ambient'),
                    media=dict(ambient=dict(name='空气 n=1', model='constant', index=1.)),
                    illumination=copy.deepcopy(CATALOG['source_defaults']), elements=[],
                    tracing=copy.deepcopy(CATALOG['trace_defaults']), analysis={},
                    metadata=dict(purpose='CLI authoritative ope-optical-model-v1 example'))

    def iface(ident, pos, rot, kind, width, before='ambient', after='ambient', radius=0.):
        p = copy.deepcopy(INTERFACE_DEFAULTS)
        p['geometry']['radius_mm'] = radius
        p['aperture'].update(width_mm=width, height_mm=width)
        p['interaction'].update(kind=kind, medium_before=before, medium_after=after)
        return dict(id=ident, name=ident, type='interface', enabled=True, position_mm=pos, rotation_deg=rot, parameters=p)

    singlet = base('agent_singlet', '单透镜点源成像', 'sequential')
    singlet['media']['glass'] = dict(name='N-BK7 @550nm n=1.5', model='constant', index=1.5)
    singlet['illumination'].update(kind='point', field_type='object_height', sampling='hexapolar', rings=6, cone_half_angle_rad=.04,
                                   lambda_nm=550., wavelengths_nm=[550.], wavelength_weights=[1.],
                                   fields=[dict(id='axis', name='轴上', offset_mm=[0., 0., 0.], tilt_deg=[0., 0.], weight=1.),
                                           dict(id='height_2mm', name='Y=2mm', offset_mm=[0., 2., 0.], tilt_deg=[0., 0.], weight=1.)])
    singlet['elements'] = [iface('STOP', [0., 0., 140.], [0., 0., 0.], 'stop', 10.),
                           iface('L1_front', [0., 0., 150.], [0., 0., 0.], 'refract', 25., after='glass', radius=75.),
                           iface('L1_back', [0., 0., 155.], [0., 0., 0.], 'refract', 25., before='glass', radius=-75.),
                           iface('CCD', [0., 0., 300.], [0., 0., 0.], 'detector', 20.)]
    singlet['analysis'].update(stop_id='STOP', detector_id='CCD', object_z_mm=0., object_cone_rad=.04)

    splitter = base('agent_splitter', '45° 分光双探测光路', 'nonsequential')
    splitter['illumination'].update(width_mm=4., height_mm=2., samples_x=9, samples_y=7, lambda_nm=550.)
    splitter['elements'] = [
        dict(id='BS', name='BS', type='splitter', enabled=True, position_mm=[0., 0., 50.], rotation_deg=[0., -45., 0.], parameters={**copy.deepcopy(DEFAULTS['splitter']), 'reflectance': .25, 'transmittance': .75}),
        dict(id='CCD_T', name='CCD_T', type='detector', enabled=True, position_mm=[0., 0., 100.], rotation_deg=[0., 0., 0.], parameters={**copy.deepcopy(DEFAULTS['detector']), 'width_mm': 10., 'height_mm': 10.}),
        dict(id='CCD_R', name='CCD_R', type='detector', enabled=True, position_mm=[50., 0., 50.], rotation_deg=[0., 90., 0.], parameters={**copy.deepcopy(DEFAULTS['detector']), 'width_mm': 10., 'height_mm': 10.}),
    ]
    splitter['analysis']['detector_id'] = 'CCD_T'

    folded = base('folded_mirror', '90° 折返反射光路', 'sequential')
    folded['illumination'].update(width_mm=10., height_mm=10., samples_x=9, samples_y=9, lambda_nm=532.)
    folded['elements'] = [
        iface('M1', [0., 0., 50.], [45., 0., 0.], 'mirror', 30.),
        iface('CCD', [0., 100., 50.], [-90., 0., 0.], 'detector', 30.),
    ]
    folded['analysis'].update(detector_id='CCD')

    littrow = base('grating_littrow', '532nm 反射光栅示例', 'nonsequential')
    littrow['illumination'].update(width_mm=6., height_mm=6., samples_x=7, samples_y=7, lambda_nm=532.)
    littrow['elements'] = [
        dict(id='G1', name='G1', type='grating', enabled=True, position_mm=[0., 0., 100.], rotation_deg=[19.8, 0., 0.], parameters={**copy.deepcopy(DEFAULTS['grating']), 'grooves_mm': 1200., 'order': 1, 'groove_angle_deg': 0.}),
        dict(id='CCD', name='CCD', type='detector', enabled=True, position_mm=[0., 3.3, 20.], rotation_deg=[180., 0., 0.], parameters={**copy.deepcopy(DEFAULTS['detector']), 'width_mm': 20., 'height_mm': 20.}),
    ]
    littrow['analysis']['detector_id'] = 'CCD'

    out_models = {k: normalize(v) for k, v in (('singlet', singlet), ('splitter', splitter), ('folded_mirror', folded), ('grating_littrow', littrow))}
    from .agent_tools import extra_system_templates
    out_models.update(extra_system_templates())
    return out_models


def examples(ident=None, fmt='scene'):
    if fmt == 'model':
        models = _model_examples()
        if ident is None:
            return {k: dict(id=v['id'], name=v['name'], mode=v['mode'], elements=len(v['elements'])) for k, v in models.items()}
        if ident not in models:
            raise ValueError('Unknown model example; choose from ' + ', '.join(models))
        return models[ident]
    if ident is None:return copy.deepcopy(CATALOG['examples'])
    data=json.loads(files(__package__).joinpath('scene_examples.json').read_text(encoding='utf-8'))
    if ident not in data:raise ValueError('Unknown example')
    return data[ident]

def capabilities(summary=False):
    from .optical_model import CONTRACT
    if summary:
        model_ex_keys = list(_model_examples().keys())
        return dict(
            schema='ope-capabilities-summary-v1',
            authoritative_input='ope-optical-model-v1 (or ope-optical-project-v1)',
            operations=['source', 'schema', 'guide', 'capabilities', 'examples', 'validate', 'audit', 'patch', 'add-element', 'auto-focus', 'convergence', 'interferometry', 'geometry', 'trace', 'inspect', 'render', 'postprocess', 'performance', 'analyze', 'compensate', 'scan', 'wave', 'export', 'exchange'],
            element_types=[t['type'] if isinstance(t, dict) else t for t in CATALOG['types']] + ['interface'],
            materials=list(CATALOG['materials'].keys()),
            coatings=['ideal_ar', 'scalar (R/T/phase)', 'multilayer (2x2 Abeles TMM)', 'smm (angle/wavelength complex table)'],
            directional_monitors=['both', 'forward', 'backward (lossless inline absorb=false return monitor)'],
            curved_gratings='Vectorized SoA spherical/conic/cylindrical gratings with exact Fermat local groove vector and coherent chord phase',
            interferometry_modes=['sequential_superposition', 'export_npz', 'remix_routes', 'ftpsi_spectrum'],
            zmx_bridge=dict(
                commands=['inspect-zmx', 'split-configs', 'strip-ignored', 'zmx-to-ope', 'zmx-to-nonseq', 'ope-to-zmx', 'ope-to-zmx-nsc'],
                detector_placements=['behind_source', 'cavity_tap', 'cavity_inline'],
                extended_surfaces=['DGRATING', 'FZERNIKE', 'SZERNIKE', 'cylindrical TOROIDAL', 'COAT (I.XX / AR / IDEAL_AR)'],
                mce_operands=['IGNR', 'THIC', 'CRVT/CURV', 'CONN/CONI', 'PRAM/PARM', 'SDIA/APMX/APMN', 'GLSS', 'COTN', 'EDVA', 'WAVE', 'WLWT', 'PRWV', 'XFIE', 'YFIE', 'FWGT', 'APER', 'STPS', 'AFOC', 'TEMP', 'PRES'],
            ),
            spatial_coherence_modes=['independent', 'coherent', 'field_trace', 'auto'],
            wave_methods=['asm', 'blas', 'fresnel', 'fraunhofer', 'asr', 'sa_asm'],
            compensation_methods=['direct-fermat', 'direct-newton', 'bidirectional', 'torch-lbfgs', 'scipy-lbfgs'],
            compensation_notes='direct-fermat, direct-newton, and bidirectional run PyTorch-free on NumPy/SciPy; CLI, GUI, MCP, and compensate_wavefront default to direct-newton',
            mcp_server='optics-mcp.cmd (or python -m ope_optics.mcp_server)',
            units=CONTRACT['units'],
            rotation_convention=CONTRACT['units_description']['rotation'],
            aperture_note='width_mm/height_mm are full widths (circle diameter), NOT Zemax semi-diameter',
            model_examples=model_ex_keys,
            extended_source='illumination.extended, optics.cmd source or MCP ope_source. See docs/EXTENDED_SOURCES.md',
            quickstart=[
                'optics.cmd schema add-element',
                'optics.cmd guide --format markdown',
                'optics.cmd exchange inspect-zmx system.zmx',
                'optics.cmd exchange zmx-to-nonseq cavity.zmx --detector-placement cavity_inline --ar-upstream --out cav.ope.json',
                'optics.cmd examples --format model keplerian_expander --out model.json',
                'optics.cmd add-element model.json --type lens --focal-mm 60 --coating ideal_ar --after M1 --spacing-mm 40 --out m2.json',
                'optics.cmd auto-focus m2.json --out m3.json',
                'optics.cmd inspect m3.json --out-dir out_inspect',
                'optics.cmd convergence model.json --format markdown',
                'optics.cmd interferometry cavity.zmx --mode sequential_superposition --configs 1,2,3 --out-plot fringes.png',
                'optics.cmd render out_inspect/trace.json --out dashboard.png',
            ],
            documentation=dict(start_here='docs/AGENT_QUICKSTART.md', principles='docs/PRINCIPLES.md', skill='skills/ope-optics/SKILL.md', cli_api='API.md', model_contract='docs/OPTICS_DATA_CONTRACT.md'),
        )
    out=copy.deepcopy(CATALOG);out.update(physical_contract=copy.deepcopy(CONTRACT),backend=dict(name='python-cpu',version=__version__,source_sha256=backend_fingerprint()),notes=['GUI, CLI and HTTP use the same Python dispatcher and optical operators.','Configuration validation does not qualify detector connectivity.','FP is an Airy power response; diffuser samples angles; coherent phase is unavailable after either.'])
    jones_example=SCHEMA['$defs']['traceOptions']['properties']['jones_uv']['examples'][0]
    out['polarized_trace']=dict(operation='trace',option='jones_uv',example=dict(jones_uv=copy.deepcopy(jones_example),detail='hits'),
        output='Complex Cartesian ray amplitudes with per-launch phase reference and vacuum wavelength',
        dielectric='Uncoated real-index interfaces, including total internal reflection',
        reflective='Declared phase on a specular mirror or symmetric splitter',
        detector='Per-path field samples and OPL; spatial_coherence=coherent reconstructs overlapping wavefronts on detector pixels',
        spatial_coherence=SCHEMA['$defs']['traceOptions']['properties']['spatial_coherence'])
    out['documentation']=dict(start_here='docs/AGENT_QUICKSTART.md',cli_api='API.md',
        model_contract='docs/OPTICS_DATA_CONTRACT.md',principles='docs/PRINCIPLES.md',exchange='docs/PRINCIPLES.md',
        modeling_recipes='python_backend/examples/build_agent_models.py',
        sequential_example='python_backend/examples/agent_singlet.json',
        nonsequential_example='python_backend/examples/agent_splitter.json')
    return out

def execute(operation,document,options=None,progress=None):
    descriptor=request(operation,document,options);doc=descriptor['document'];opt=descriptor['options'];start=time.perf_counter()
    from .optical_model import is_model,project_model,normalize as model_normalize,native_document,physical_scene,describe
    doc=project_model(doc)
    physical=is_model(doc)
    if physical:doc=model_normalize(doc)
    if operation=='performance':
        from .performance import analyze_performance
        from .optical_model import import_model
        result=analyze_performance(doc if physical else import_model(doc),opt,progress)
    elif operation in('analyze','compensate'):
        from .workflow import analyze,compensate
        if operation=='compensate':
            if opt.get('basis')!='legacy8':
                from .wavefront_compensation import compensate_wavefront
                result=compensate_wavefront(doc,opt,progress)
            else:
                compiled=native_document(doc)if physical else doc
                result=compensate(compiled,opt,progress)
                if not physical:return result
        else:
            compiled=native_document(doc)if physical else doc
            result=analyze(compiled,progress)
            if not physical:return result
    elif operation=='trace'and physical:
        from .propagation import trace_model
        result=trace_model(doc,progress=progress,**opt)
    elif operation in('geometry','validate')and physical:
        result=describe(doc)
        if operation=='validate':result.update(valid=True,scope='physical_configuration_and_geometry')
    else:
        result=None
    hook=lambda done,total:progress(dict(phase=operation,completed=done,total=total))if progress else None
    if result is not None:pass
    elif operation=='trace':
        from .nonsequential import trace_document
        from .scene_geometry import geometry
        if 'system'in doc:
            from .model_bridge import scene_from_sequential
            trace_input=scene_from_sequential(doc)
        else:trace_input=doc
        legacy_options = dict(opt)
        if legacy_options.pop('spatial_coherence') == 'coherent':
            raise ValueError('Single-mode detector reconstruction requires an ope-optical-model-v1; import the legacy document first.')
        result=trace_document(trace_input,**legacy_options,progress=hook)
        if opt['detail']in('full','display'):result['geometry']=geometry(result['scene'])
    elif operation=='scan':
        from .spectrum import scan_document
        result=scan_document(physical_scene(doc)if physical else doc,**opt,progress=hook)
    elif operation=='wave':
        from .scalar import normalize as wave_normalize,compute
        if physical:
            if not doc.get('wave'):raise ValueError('No scalar field propagation configuration in this optical model')
            if doc['wave'].get('handoff'):
                # Reconstruct the transient solver view from the authoritative
                # elements/source. Never retain a second optical layout in wave.
                wave_input=physical_scene(doc,nearest=True);wave_input['wave']=copy.deepcopy(doc['wave'])
            else:wave_input=doc['wave']
        else:wave_input=doc
        config=wave_normalize(wave_input)
        if config.get('handoff'):
            from .handoff import compute
        result=compute(wave_input,**opt,progress=hook)
    elif operation=='geometry':
        from .scene_geometry import geometry
        if 'system'in doc:
            from .workflow import surface_meshes
            from .io import system_from_dict
            result=dict(schema='ope-geometry-v1',geometry=surface_meshes(system_from_dict(doc)))
        else:result=dict(schema='ope-geometry-v1',model=geometry(doc))
    elif operation=='validate':
        model=compile_scene(doc);result=dict(schema='ope-validation-v1',valid=True,scope='configuration_and_geometry',scene=model['scene'],components=len(model['scene']['components']),enabled_components=len(model['objects']),surfaces=len(model['stages']))
    else:raise ValueError('Unknown operation')
    import scipy
    result=jsonable(result);result['execution']=dict(schema='ope-execution-record-v1',state='completed',request=descriptor,request_sha256=digest(descriptor),canonicalization='ope-binary64-tree-v1',backend=dict(name='python-cpu',version=__version__,source_sha256=backend_fingerprint(),python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__),elapsed_s=time.perf_counter()-start)
    return result
