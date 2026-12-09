"""Scene CLI: same dispatcher and immutable request metadata as HTTP/GUI."""
import argparse,copy,json,os,sys,tempfile
from pathlib import Path
from . import __version__
from .api import execute,examples,capabilities
from .exports import export_csv

def calculation(operation,doc,opt,timeout,progress):
    """Reuse the HTTP task manager, including cancellation, timeout and limits."""
    from .service import Jobs
    import time
    if not 1<=timeout<=3600000:raise ValueError('timeout-ms must be 1..3600000')
    jobs=Jobs(Path.cwd(),timeout=timeout/1000,max_retained=1)
    try:
        job=jobs.create(dict(operation=operation,document=doc,options=opt));last=None
        while True:
            state=jobs.get(job['id'])
            if progress and state['progress']!=last and state['progress']is not None:last=state['progress'];progress(last)
            if state['state']=='completed':return state['result']
            if state['state']in('failed','cancelled'):raise ValueError(state.get('error',{}).get('message','Cancelled'))
            time.sleep(.03)
    finally:jobs.close()

def read(path,max_bytes=256*1024*1024):
    text=sys.stdin.read(max_bytes+1)if path=='-'else Path(path).read_text(encoding='utf-8-sig')
    if len(text.encode('utf-8'))>max_bytes:raise ValueError(f'Input exceeds {max_bytes//(1024*1024)} MiB')
    return json.loads(text.lstrip('\ufeff'),parse_constant=lambda x:(_ for _ in ()).throw(ValueError('Nonfinite JSON')))

def write(path,text,force):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists()and not force:raise FileExistsError('Output exists; use --force: '+str(p))
    fd,name=tempfile.mkstemp(prefix='.ope-',dir=p.parent)
    binary=isinstance(text,(bytes,bytearray))
    data_bytes=bytes(text)if binary else text.encode('utf-8')
    try:
        if binary:
            with os.fdopen(fd,'wb')as f:f.write(data_bytes)
        else:
            with os.fdopen(fd,'w',encoding='utf-8',newline='')as f:f.write(text)
        if force:os.replace(name,p)
        else:
            try:os.link(name,p)
            except OSError:
                if binary:
                    with p.open('xb')as f:f.write(data_bytes)
                else:
                    with p.open('x',encoding='utf-8',newline='')as f:f.write(text)
        return dict(path=str(p.resolve()),bytes=len(data_bytes))
    finally:
        if os.path.exists(name):os.unlink(name)

def _resolve_list_key(target, key, op='replace'):
    if isinstance(key, str) and key.startswith('@'):
        ident = key[1:]
        for idx, item in enumerate(target):
            if isinstance(item, dict) and item.get('id') == ident:
                return idx
        raise ValueError('No element/model with id ' + ident)
    if key == '-' and op == 'add':
        return len(target)
    return int(key)


def patch(raw,changes):
    from .scene import normalize
    from .optical_model import is_model,normalize as normalize_model,project_model
    doc=copy.deepcopy(raw['scene']if raw.get('schema')=='ope-v03'else raw)
    for item in changes:
        if not isinstance(item,dict):raise ValueError('Each patch operation must be an object')
        op=item.get('op','replace')
        if op not in('add','replace','remove'):raise ValueError('Unknown patch operation: '+str(op))
        if op!='remove'and'value'not in item:raise ValueError(f"Patch op '{op}' requires 'value'")
        pointer=item.get('path','')
        if not isinstance(pointer,str)or not pointer.startswith('/')or __import__('re').search(r'~(?![01])',pointer):raise ValueError('Invalid JSON pointer')
        keys=[k.replace('~1','/').replace('~0','~')for k in pointer[1:].split('/')]
        allowed=('name','models','active_model_id')if doc.get('schema')=='ope-optical-project-v1'else('id','name','mode','environment','media','illumination','elements','tracing','analysis','metadata','wave')if is_model(doc)else('id','name','source','settings','components','analysis','metadata','wave','display')
        if keys[0]not in allowed or any(k in('__proto__','constructor','prototype')for k in keys):raise ValueError('Forbidden patch path')
        target=doc
        for k in keys[:-1]:
            if isinstance(target,list):
                idx=_resolve_list_key(target,k)
                if not 0<=idx<len(target):raise ValueError('Patch index out of range')
                target=target[idx]
            elif isinstance(target,dict):
                if k not in target:raise ValueError(f'Patch path segment does not exist: {k!r} in {pointer}')
                target=target[k]
            else:
                raise ValueError(f'Patch path traverses non-container at {k!r} in {pointer}')
        key=keys[-1]
        if isinstance(target,list):
            idx=_resolve_list_key(target,key,op)
            if idx<0 or idx>len(target)-(op!='add'):raise ValueError('Patch index out of range')
            if op=='remove':target.pop(idx)
            elif op=='add':target.insert(idx,item['value'])
            else:target[idx]=item['value']
        elif isinstance(target,dict):
            if op!='add'and key not in target:raise ValueError('Patch path does not exist: '+pointer)
            if op=='remove':del target[key]
            else:target[key]=item['value']
        else:
            raise ValueError(f'Patch target parent is not an object or array for {pointer}')
    if doc.get('schema')=='ope-optical-project-v1':
        project_model(doc);doc['models']=[normalize_model(m)for m in doc['models']];return doc
    return normalize_model(doc)if is_model(doc)else normalize(doc)

def _add_input_arg(sp, *, help_text='Input model JSON path (or - for stdin)'):
    sp.add_argument('input', nargs='?', help=help_text)
    sp.add_argument('--input', dest='input_flag', help='Named alias for positional input path')
    sp.add_argument('--prescription', help=argparse.SUPPRESS)


def _add_out_flags(sp, *, allow_dir=False):
    sp.add_argument('--out', help='Output file path')
    if allow_dir:
        sp.add_argument('--out-dir', help='Output directory path')
    sp.add_argument('--force', action='store_true', help='Overwrite existing output file(s)')


def _add_options_flags(sp):
    sp.add_argument('--options', help='JSON object of calculation options (prefer --options-file on Windows)')
    sp.add_argument('--options-file', help='UTF-8 JSON options file (avoids Windows .cmd shell quoting issues)')


def _add_patch_flags(sp):
    sp.add_argument('--patch', help='JSON Patch array file applied before running')
    sp.add_argument('--set', action='append', default=[], help='Inline override /path=value (supports @ID, e.g. /elements/@L1/parameters/thickness_mm=3.5)')
    sp.add_argument('--remove', action='append', default=[], help='Remove a field at JSON Pointer /path (supports @ID, e.g. /elements/@L1_front/parameters/interaction/coating)')


def _add_exec_flags(sp):
    sp.add_argument('--progress', action='store_true', help='Stream JSON progress updates to stderr')
    sp.add_argument('--timeout-ms', type=int, default=300000, help='Calculation timeout in ms (1..3600000)')


def _add_compact_flags(sp):
    sp.add_argument('--compact', action='store_true', help='Return compact summary JSON on stdout instead of full payload')
    sp.add_argument('--max-stdout-kb', type=int, help='Auto-switch to compact summary if stdout JSON exceeds N KiB without --out/--out-dir')


def build_parser():
    """Build per-command AgentArgumentParser subparsers (shared by CLI execution and `schema`)."""
    from .cli_schema import AgentArgumentParser

    p = AgentArgumentParser(
        prog='ope-optics',
        description='Unified optical CLI. Start with `guide --format markdown`, `schema <command>`, `capabilities --summary`, or `inspect <model|zmx> --out-dir <dir>`.',
    )
    sub = p.add_subparsers(dest='operation', required=True)
    subs = {}

    def _sp(name, desc):
        sp = sub.add_parser(name, help=desc, description=desc)
        subs[name] = sp
        return sp

    sp = _sp('schema', 'Print compact machine-readable JSON argument schema for any command')
    sp.add_argument('command', nargs='?', help='Command name (e.g. add-element, trace, zmx-to-ope, or exchange)')
    sp.add_argument('subcommand', nargs='?', help='Optional exchange subcommand when command is exchange')
    _add_out_flags(sp)

    sp = _sp('guide', 'Show conventions and standard workflows for CLI and AI agents')
    sp.add_argument('input', nargs='?', choices=('all', 'overview', 'modeling', 'results', 'zemax', 'postprocess'), help='Optional guide topic')
    sp.add_argument('--format', choices=('json', 'markdown'), help='Output format (default: json)')
    _add_out_flags(sp)

    sp = _sp('capabilities', 'List supported element types, materials, coatings, wave/ZMX methods, and units')
    sp.add_argument('--summary', action='store_true', help='Return compact CLI capabilities summary')
    _add_compact_flags(sp)
    _add_out_flags(sp)

    sp = _sp('examples', 'List or export built-in optical system archetype templates')
    sp.add_argument('input', nargs='?', help='Template ID (omit to list all available templates)')
    sp.add_argument('--format', choices=('scene', 'model'), default='scene', help='Output schema format (use model for ope-optical-model-v1)')
    _add_out_flags(sp)

    sp = _sp('validate', 'Validate and normalize an optical model or project JSON')
    _add_input_arg(sp)
    _add_patch_flags(sp)
    _add_options_flags(sp)
    _add_compact_flags(sp)
    _add_out_flags(sp)

    sp = _sp('patch', 'Edit an optical model on a copy using JSON Pointer / @ID selectors')
    _add_input_arg(sp)
    _add_patch_flags(sp)
    _add_out_flags(sp)

    sp = _sp('source', 'Inspect illumination or configure an extended source on a copy. See docs/EXTENDED_SOURCES.md')
    _add_input_arg(sp)
    sp.add_argument('--config', help='JSON illumination overrides. An extended object replaces the previous profile.')
    sp.add_argument('--csv', help='Weighted ax_mrad,ay_mrad,weight or x_mm,y_mm,ax_mrad,ay_mrad,weight rows')
    sp.add_argument('--samples-out', help='Export normalized local angular samples or joint measured rays as CSV')
    sp.add_argument('--model-out', help='Save the updated portable model/project here. --out writes diagnostics.')
    _add_out_flags(sp)

    sp = _sp('audit', 'Run deterministic 3D geometry, aperture, and surface-sequence sanity audit')
    _add_input_arg(sp, help_text='Input model JSON or .zmx path')
    sp.add_argument('--config', type=int, default=None, help='1-based Zemax multi-configuration index when loading a .zmx file')
    sp.add_argument('--engine', choices=('auto', 'text', 'native'), default='auto', help='ZMX backend engine for .zmx inputs')
    sp.add_argument('--agf-dir', help='Optional directory containing .AGF glass catalogs for .zmx inputs')
    sp.add_argument('--format', choices=('json', 'markdown'), help='Output format (default: json)')
    _add_out_flags(sp)

    sp = _sp('inspect', 'One-shot system audit + trace + performance + report.md + PNG plots')
    _add_input_arg(sp, help_text='Input model JSON or .zmx path')
    sp.add_argument('--coherence', choices=('independent', 'coherent', 'field_trace', 'auto'), help='Spatial coherence / unified field-tracing mode (default: auto)')
    sp.add_argument('--plot', action='store_true', help='Render headless PNG visualization plots')
    sp.add_argument('--check-convergence', action='store_true', help='Run coherent path-truncation convergence sweep inside inspect')
    sp.add_argument('--config', type=int, default=None, help='1-based Zemax multi-configuration index when loading a .zmx file')
    sp.add_argument('--engine', choices=('auto', 'text', 'native'), default='auto', help='ZMX backend engine for .zmx inputs')
    sp.add_argument('--agf-dir', help='Optional directory containing .AGF glass catalogs for .zmx inputs')
    sp.add_argument('--no-zmx-coatings', action='store_true', help='When loading a .zmx file directly, keep COAT names as metadata only')
    sp.add_argument('--format', choices=('json', 'markdown'), help='Output format (default: json)')
    _add_compact_flags(sp)
    _add_out_flags(sp, allow_dir=True)

    sp = _sp('add-element', 'Semantically place and auto-align an optical element along the actual 3D chief ray')
    _add_input_arg(sp)
    sp.add_argument('--type', dest='elem_type', choices=('lens', 'cylindrical_lens', 'mirror', 'plate', 'birefringent_plate', 'splitter', 'stop', 'grating', 'jones', 'detector'), help='Element type to add')
    sp.add_argument('--id', dest='elem_id', help='Optional element ID')
    sp.add_argument('--name', dest='elem_name', help='Optional display name')
    sp.add_argument('--after', help='Upstream element ID or SOURCE to place after')
    sp.add_argument('--spacing-mm', type=float, default=20.0, help='Distance downstream along chief ray (mm)')
    sp.add_argument('--branch', default='primary', choices=('primary', 'R', 'T'), help='Splitter/mirror branch to follow')
    sp.add_argument('--tilt-deg', help='Relative local tilt [rx,ry,rz] deg (JSON or rx,ry,rz)')
    sp.add_argument('--diameter-mm', type=float, default=25.0, help='Full clear aperture / diameter (mm)')
    sp.add_argument('--thickness-mm', type=float, help='Center thickness (mm)')
    sp.add_argument('--focal-mm', type=float, help='Target EFL (mm) for lens; auto-solves thick-lens radii')
    sp.add_argument('--radius-mm', type=float, help='Surface curvature radius (mm) for grating/mirror')
    sp.add_argument('--conic', type=float, help='Conic constant for grating/mirror')
    sp.add_argument('--profile', choices=('sphere', 'conic', 'cylinder_u', 'cylinder_v'), help='Surface profile')
    sp.add_argument('--material', help='Material preset (N-BK7, fused_silica, CaF2, SF11, calcite, quartz) or media ID')
    sp.add_argument('--index', type=float, help='Custom constant refractive index')
    sp.add_argument('--inline', action='store_true', help='Non-absorbing inline detector monitor')
    sp.add_argument('--direction-filter', choices=('both', 'forward', 'backward'), help='Directional filter for detector')
    sp.add_argument('--coating', help='Coating JSON object or Zemax COAT token (ideal_ar, AR, I.96, I.50)')
    sp.add_argument('--coating-front', help='Front surface coating JSON or COAT token (lens/plate)')
    sp.add_argument('--coating-back', help='Back surface coating JSON or COAT token (lens/plate)')
    sp.add_argument('--wedge-x-deg', type=float, help='Rear face wedge X angle (deg) for lens/plate')
    sp.add_argument('--wedge-y-deg', type=float, help='Rear face wedge Y angle (deg) for lens/plate')
    sp.add_argument('--grating-mode', choices=('reflection', 'transmission'), help='Grating diffraction mode')
    sp.add_argument('--coherent-grating', action='store_true', help='Enable coherent Fermat chord phase and TE/TM efficiencies')
    sp.add_argument('--orders', help='Multi-order grating table as JSON list')
    sp.add_argument('--vls-coeffs', help='1D VLS grating polynomial coefficients [h1, h2, ...] as JSON list')
    sp.add_argument('--zones', help='Spatial zone definitions as JSON list (for planar grating or jones element)')
    sp.add_argument('--scattering-table', help='External RCWA/LIVIA k_parallel scattering table as JSON object')
    sp.add_argument('--jones-kind', choices=('bypass', 'absorb', 'polarizer', 'waveplate', 'rotator', 'custom'), help='Ideal Jones operator kind')
    sp.add_argument('--axis-deg', type=float, help='Linear polarizer transmission axis angle (deg)')
    sp.add_argument('--fast-axis-deg', type=float, help='Waveplate fast axis angle (deg)')
    sp.add_argument('--retardance-waves', type=float, help='Waveplate retardance in waves (e.g. 0.25 for QWP, 0.5 for HWP)')
    sp.add_argument('--waveplate-type', choices=('qwp', 'hwp'), help='Waveplate shorthand (qwp or hwp)')
    sp.add_argument('--angle-deg', type=float, help='Polarization rotator angle (deg)')
    _add_options_flags(sp)
    _add_out_flags(sp)

    sp = _sp('auto-focus', 'Automatically move a detector to the 3D best focal plane and align its normal')
    _add_input_arg(sp)
    sp.add_argument('--detector', help='Target detector element ID')
    sp.add_argument('--defocus-mm', type=float, default=0.0, help='Axial offset from best 3D focus (mm)')
    sp.add_argument('--tilt-deg', help='Optional relative tilt [rx,ry,rz] deg (JSON or rx,ry,rz)')
    _add_out_flags(sp)

    sp = _sp('convergence', 'Sweep max_events to verify multi-reflection coherent path-truncation convergence')
    _add_input_arg(sp)
    sp.add_argument('--detector', help='Target detector ID')
    sp.add_argument('--coherence', choices=('independent', 'coherent', 'field_trace', 'auto'), help='Spatial coherence mode (default: coherent)')
    sp.add_argument('--events', help='Comma-separated max_events list, e.g. 6,10,16')
    sp.add_argument('--max-events-cap', type=int, default=24, help='Maximum max_events cap for automatic sweep')
    sp.add_argument('--format', choices=('json', 'markdown'), help='Output format (default: json)')
    _add_options_flags(sp)
    _add_out_flags(sp)

    sp = _sp('interferometry', 'Post-process interferometry: sequential superposition, .npz export, route remix, route overlap, route evolution, FTPSI spectrum')
    _add_input_arg(sp, help_text='Input .zmx, .ope.json, trace JSON, or .npz archive')
    sp.add_argument('--mode', choices=('sequential_superposition', 'export_npz', 'remix_routes', 'route_overlap', 'route_evolution', 'ftpsi_spectrum'), help='Interferometry workflow mode')
    sp.add_argument('--superposition-mode', choices=('auto', 'field', 'opl'), help='Sequential superposition phase mode (default: auto)')
    sp.add_argument('--aperture-mode', choices=('intersection', 'union'), help='Sequential superposition aperture mode (default: intersection)')
    sp.add_argument('--analyzer-angles', help='Comma-separated virtual analyzer angles in deg, e.g. -60,0,60')
    sp.add_argument('--inputs', help='Comma-separated input model/trace/.zmx paths')
    sp.add_argument('--configs', help='Comma-separated 1-based Zemax config indices')
    sp.add_argument('--amplitudes', help='Comma-separated config amplitudes')
    sp.add_argument('--phases-rad', help='Comma-separated config phase offsets (rad)')
    sp.add_argument('--include-routes', help='Comma-separated route indices or substrings to keep (remix_routes)')
    sp.add_argument('--exclude-routes', help='Comma-separated route indices or substrings to drop (remix_routes)')
    sp.add_argument('--detector', help='Target detector ID')
    sp.add_argument('--field', help='Filter by field_id')
    sp.add_argument('--field-index', dest='field_index', help='0-based field/angular-mode index or "all" (route_overlap)')
    sp.add_argument('--wavelength-nm', type=float, help='Filter by wavelength (nm)')
    sp.add_argument('--grid-size', type=int, help='Evaluation grid resolution (default: 128)')
    sp.add_argument('--coherence', choices=('independent', 'coherent', 'field_trace', 'auto'), help='Spatial coherence mode')
    sp.add_argument('--engine', choices=('auto', 'text', 'native'), default='auto', help='ZMX backend engine for .zmx inputs')
    sp.add_argument('--agf-dir', help='Optional directory containing .AGF glass catalogs')
    sp.add_argument('--out-plot', help='Optional PNG plot output path')
    _add_options_flags(sp)
    _add_out_flags(sp)

    sp = _sp('render', 'Render headless PNG layout, detector, interference, or performance dashboard plots')
    _add_input_arg(sp, help_text='Input model or result JSON path')
    sp.add_argument('--detector', help='Target detector ID')
    sp.add_argument('--projection', default='auto', choices=('auto', 'XZ', 'YZ', 'XY'), help='2D layout projection plane')
    _add_out_flags(sp, allow_dir=True)

    sp = _sp('postprocess', 'Summarize trace/performance JSON or .npz archive into quantitative metrics (JSON/Markdown/CSV)')
    _add_input_arg(sp, help_text='Input result JSON or .npz archive path')
    sp.add_argument('--detector', help='Filter by detector ID')
    sp.add_argument('--field', help='Filter by field_id')
    sp.add_argument('--field-index', dest='field_index', help='0-based field/angular-mode index or "all" (route_overlap)')
    sp.add_argument('--wavelength-nm', type=float, help='Filter by wavelength (nm)')
    sp.add_argument('--surface', help='Inspect specific surface_id')
    sp.add_argument('--top', type=int, default=10, help='Top N routes to display')
    sp.add_argument('--format', choices=('json', 'markdown', 'csv'), help='Output format')
    _add_out_flags(sp)

    sp = _sp('export', 'Export trace/scan/wave results to CSV or binary complex-field .npz archive')
    _add_input_arg(sp, help_text='Input trace/scan/wave result or model JSON path')
    sp.add_argument('--kind', choices=('rays', 'hits', 'detectors', 'scan', 'field', 'performance', 'by_group', 'routes', 'interference', 'interference_npz'), help='Export artifact type')
    sp.add_argument('--detector', help='Target detector ID (for interference_npz)')
    _add_patch_flags(sp)
    _add_out_flags(sp)

    sp = _sp('geometry', 'Compile and inspect global 3D surface geometry, vertices, normals, and apertures')
    _add_input_arg(sp)
    sp.add_argument('--detector', help='Optional detector ID')
    sp.add_argument('--plot', action='store_true', help='Render headless layout PNG alongside --out-dir')
    sp.add_argument('--projection', default='auto', choices=('auto', 'XZ', 'YZ', 'XY'), help='2D layout projection plane')
    _add_patch_flags(sp)
    _add_options_flags(sp)
    _add_compact_flags(sp)
    _add_out_flags(sp, allow_dir=True)

    sp = _sp('trace', 'Run sequential or non-sequential ray / coherent / unified field tracing')
    _add_input_arg(sp)
    sp.add_argument('--detail', choices=('summary', 'hits', 'display', 'full'), help='Returned trace detail level')
    sp.add_argument('--detector', help='Target detector ID')
    sp.add_argument('--plane', type=int, help='Stop tracing after 0-based surface index')
    sp.add_argument('--coherence', choices=('independent', 'coherent', 'field_trace', 'auto'), help='Spatial coherence / unified field-tracing mode')
    sp.add_argument('--plot', action='store_true', help='Render headless PNG plots alongside --out-dir')
    sp.add_argument('--projection', default='auto', choices=('auto', 'XZ', 'YZ', 'XY'), help='2D layout projection plane')
    _add_patch_flags(sp)
    _add_options_flags(sp)
    _add_exec_flags(sp)
    _add_compact_flags(sp)
    _add_out_flags(sp, allow_dir=True)

    sp = _sp('scan', 'Run spectral or parameter scan on an optical model')
    _add_input_arg(sp)
    sp.add_argument('--detector', help='Target detector ID')
    sp.add_argument('--plot', action='store_true', help='Render headless PNG plots alongside --out-dir')
    sp.add_argument('--projection', default='auto', choices=('auto', 'XZ', 'YZ', 'XY'), help='2D layout projection plane')
    _add_patch_flags(sp)
    _add_options_flags(sp)
    _add_exec_flags(sp)
    _add_compact_flags(sp)
    _add_out_flags(sp, allow_dir=True)

    sp = _sp('wave', 'Run wave-optics propagation (ASM, BLAS, Fresnel, Fraunhofer, 3D ASR, SA-ASM)')
    _add_input_arg(sp)
    sp.add_argument('--detector', help='Target detector ID')
    sp.add_argument('--plane', type=int, help='Stop ray handoff after 0-based surface index')
    sp.add_argument('--plot', action='store_true', help='Render headless PNG plots alongside --out-dir')
    sp.add_argument('--projection', default='auto', choices=('auto', 'XZ', 'YZ', 'XY'), help='2D layout projection plane')
    _add_patch_flags(sp)
    _add_options_flags(sp)
    _add_exec_flags(sp)
    _add_compact_flags(sp)
    _add_out_flags(sp, allow_dir=True)

    sp = _sp('performance', 'Evaluate sequential imaging performance (spot RMS, OPD, PSF, MTF, distortion, Seidel)')
    _add_input_arg(sp)
    sp.add_argument('--detector', help='Target detector ID')
    sp.add_argument('--plot', action='store_true', help='Render headless PNG plots alongside --out-dir')
    sp.add_argument('--projection', default='auto', choices=('auto', 'XZ', 'YZ', 'XY'), help='2D layout projection plane')
    _add_patch_flags(sp)
    _add_options_flags(sp)
    _add_exec_flags(sp)
    _add_compact_flags(sp)
    _add_out_flags(sp, allow_dir=True)

    sp = _sp('analyze', 'Run sequential wavefront and aberration analysis')
    _add_input_arg(sp)
    sp.add_argument('--detector', help='Target detector ID')
    _add_patch_flags(sp)
    _add_options_flags(sp)
    _add_exec_flags(sp)
    _add_compact_flags(sp)
    _add_out_flags(sp, allow_dir=True)

    sp = _sp('compensate', 'Compensate wavefront via direct-newton (default, PyTorch-free), direct-fermat, bidirectional back-trace, or PyTorch/SciPy L-BFGS')
    _add_input_arg(sp)
    sp.add_argument('--grid', type=int, help='Alias for options.grid_size')
    sp.add_argument('--iterations', type=int, help='Alias for options.max_iterations')
    from .execution import SCHEMA
    rules = SCHEMA['$defs']['compensateOptions']['properties']
    sp.add_argument('--method', choices=rules['method']['enum'], help='Solver, default '+rules['method']['default'])
    sp.add_argument('--pupil-scope', choices=rules['pupil_scope']['enum'], help=rules['pupil_scope']['description'])
    sp.add_argument('--pupil-fraction', type=float)
    sp.add_argument('--actuator', choices=rules['actuator']['enum'])
    sp.add_argument('--surface-id', help='Existing phase surface or physical sag actuator ID')
    sp.add_argument('--zernike-terms', type=int)
    sp.add_argument('--zernike-indexing', choices=rules['zernike_indexing']['enum'])
    sp.add_argument('--warm-start', dest='warm_start', action='store_true', default=None, help='Seed L-BFGS from direct-fermat initial coefficients (options.warm_start)')
    sp.add_argument('--field-index', dest='field_index', type=int, help='0-based target field index for --method bidirectional (options.field_index)')
    sp.add_argument('--detector', help='Target detector ID')
    _add_patch_flags(sp)
    _add_options_flags(sp)
    _add_exec_flags(sp)
    _add_compact_flags(sp)
    _add_out_flags(sp, allow_dir=True)

    return p, subs


def main(argv):
    from .cli_schema import compact_stdout_summary, resolve_input_arg

    p, _ = build_parser()
    doc = None
    try:
        a = p.parse_args(argv)
        out_path = getattr(a, 'out', None)
        out_dir = getattr(a, 'out_dir', None)
        force = bool(getattr(a, 'force', False))
        opt_raw = getattr(a, 'options', None)
        opt_file = getattr(a, 'options_file', None)

        if a.operation not in ('schema', 'guide', 'capabilities', 'examples'):
            inp_val = resolve_input_arg(a, required=False, command_name=a.operation)
        else:
            inp_val = getattr(a, 'input', None)

        if out_path and out_dir:
            raise ValueError('--out and --out-dir are mutually exclusive')
        if opt_raw is not None and opt_file:
            raise ValueError('Use --options or --options-file, not both')
        if inp_val == '-' and opt_file == '-':
            raise ValueError('Input and options cannot both read stdin')

        if a.operation == 'schema':
            from .cli_schema import build_command_schema
            result = build_command_schema(getattr(a, 'command', None), getattr(a, 'subcommand', None))
        elif a.operation == 'guide':
            from .postprocess import guide_data
            data = guide_data(inp_val or 'all')
            if a.format == 'markdown':
                lines = [
                    '# OPE Agent CLI Guide',
                    '',
                    f"- **Model Schema**: `{data['conventions']['authoritative_model']}`",
                    f"- **Units**: `{data['conventions']['units']}`",
                    f"- **Apertures**: {data['conventions']['aperture_difference']}",
                    f"- **Signed Distance**: {data['conventions']['signed_distance']}",
                    '',
                    '## Standard Workflow',
                    *data.get('workflow', []),
                    '',
                    '## Zemax Workflow',
                    *data.get('zemax_workflow', []),
                ]
                if data.get('cli_tips'):
                    lines.extend(['', '## Small-LLM CLI Tips', *data['cli_tips']])
                text_out = '\n'.join(lines) + '\n'
                if out_path:
                    print(json.dumps(dict(ok=True, operation='guide', outputs=[write(out_path, text_out, force)])))
                else:
                    print(text_out, end='')
                return 0
            result = data
        elif a.operation == 'capabilities':
            result = capabilities(summary=bool(a.summary or getattr(a, 'compact', False)))
        elif a.operation == 'examples':
            result = examples(inp_val, fmt=a.format or 'scene')
        elif a.operation == 'source':
            from .source_tools import run_files
            if not inp_val:
                raise ValueError('Input model or project required')
            if out_path and any(Path(out_path).resolve() == Path(path).resolve()
                                for path in (a.model_out, a.samples_out, inp_val, a.config, a.csv) if path):
                raise ValueError('Use a distinct diagnostics output path')
            result = run_files(inp_val, settings=read(a.config) if a.config else None,
                               csv_path=a.csv, model_out=a.model_out, samples_out=a.samples_out, force=force)
        elif a.operation == 'audit':
            if not inp_val:
                raise ValueError('Input model JSON or .zmx path required for audit')
            from .agent_tools import audit_optical_geometry
            from .postprocess import format_markdown
            doc = read(inp_val) if inp_val == '-' else inp_val
            result = audit_optical_geometry(doc, config=a.config, agf_dir=a.agf_dir, engine=a.engine)
            if a.format == 'markdown':
                text_out = format_markdown(result)
                if out_path:
                    print(json.dumps(dict(ok=True, operation='audit', status=result['status'], outputs=[write(out_path, text_out, force)])))
                else:
                    print(text_out, end='')
                return 0
        elif a.operation == 'inspect':
            if not inp_val:
                raise ValueError('Input model JSON or .zmx path required for inspect')
            from .agent_tools import inspect_system
            doc = read(inp_val) if inp_val == '-' else inp_val
            res = inspect_system(
                doc,
                out_dir=out_dir,
                coherence=a.coherence or 'auto',
                render_plots=True if out_dir else bool(a.plot),
                check_convergence=bool(a.check_convergence),
                config=a.config,
                agf_dir=a.agf_dir,
                engine=a.engine,
                apply_zmx_coatings=not bool(a.no_zmx_coatings),
                force=force,
            )
            if a.format == 'markdown':
                if out_path:
                    print(json.dumps(dict(ok=True, operation='inspect', outputs=[write(out_path, res['markdown_report'], force)])))
                else:
                    print(res['markdown_report'], end='')
                return 0
            if out_dir:
                print(json.dumps(dict(
                    ok=True,
                    operation='inspect',
                    model_id=res['model_id'],
                    quality=res['quality'],
                    verification_tiers=res['verification_tiers'],
                    coherence=res['coherence_mode_used'],
                    outputs=res['files'],
                )))
                return 0
            result = res
        elif a.operation == 'add-element':
            if not inp_val:
                raise ValueError('Input model JSON required for add-element')
            if not a.elem_type:
                raise ValueError('add-element requires --type <lens|mirror|plate|birefringent_plate|splitter|stop|grating|detector|cylindrical_lens>')
            from .agent_tools import add_element
            doc = read(inp_val)
            opt = read(opt_file) if opt_file else json.loads(opt_raw) if opt_raw else {}
            if not isinstance(opt, dict):
                raise ValueError('--options must be a JSON object')
            tilt = (0.0, 0.0, 0.0)
            if a.tilt_deg:
                t_raw = a.tilt_deg.strip()
                tilt = tuple(float(v) for v in (json.loads(t_raw) if t_raw.startswith('[') else t_raw.split(',')))
                if len(tilt) != 3:
                    raise ValueError('--tilt-deg expects 3 numbers [rx,ry,rz]')

            def _parse_coat_flag(raw_c):
                if raw_c is None:
                    return None
                s_c = raw_c.strip()
                return json.loads(s_c) if s_c.startswith('{') else s_c

            kwargs = dict(
                elem_type=a.elem_type, elem_id=a.elem_id, name=a.elem_name, after=a.after,
                spacing_mm=a.spacing_mm, branch=a.branch, tilt_deg=tilt,
                diameter_mm=a.diameter_mm, thickness_mm=a.thickness_mm, focal_mm=a.focal_mm,
                material=a.material, index=a.index, inline=bool(a.inline),
            )
            if a.radius_mm is not None: kwargs['radius_mm'] = a.radius_mm
            if a.conic is not None: kwargs['conic'] = a.conic
            if a.profile is not None: kwargs['profile'] = a.profile
            if a.direction_filter is not None: kwargs['direction_filter'] = a.direction_filter
            if a.coating is not None: kwargs['coating'] = _parse_coat_flag(a.coating)
            if a.coating_front is not None: kwargs['coating_front'] = _parse_coat_flag(a.coating_front)
            if a.coating_back is not None: kwargs['coating_back'] = _parse_coat_flag(a.coating_back)
            if a.wedge_x_deg is not None: kwargs['wedge_x_deg'] = a.wedge_x_deg
            if a.wedge_y_deg is not None: kwargs['wedge_y_deg'] = a.wedge_y_deg
            if a.grating_mode is not None: kwargs['grating_mode'] = a.grating_mode
            if a.coherent_grating: kwargs['coherent_grating'] = True
            if a.orders is not None: kwargs['orders'] = json.loads(a.orders)
            if a.vls_coeffs is not None: kwargs['vls_coeffs'] = json.loads(a.vls_coeffs)
            if a.zones is not None: kwargs['zones'] = json.loads(a.zones)
            if a.scattering_table is not None: kwargs['scattering_table'] = json.loads(a.scattering_table)
            if a.jones_kind is not None: kwargs['jones_kind'] = a.jones_kind
            if a.axis_deg is not None: kwargs['axis_deg'] = a.axis_deg
            if a.fast_axis_deg is not None: kwargs['fast_axis_deg'] = a.fast_axis_deg
            if a.retardance_waves is not None: kwargs['retardance_waves'] = a.retardance_waves
            if a.waveplate_type is not None: kwargs['waveplate_type'] = a.waveplate_type
            if a.angle_deg is not None: kwargs['angle_deg'] = a.angle_deg
            kwargs.update(opt)
            added_res = add_element(doc, **kwargs)
            if out_path:
                out_info = write(out_path, json.dumps(added_res['model'], ensure_ascii=True, indent=2, allow_nan=False) + '\n', force)
                print(json.dumps(dict(ok=True, operation='add-element', added=added_res['added'], outputs=[out_info])))
                return 0
            result = added_res
        elif a.operation == 'interferometry':
            from .agent_tools import analyze_interferometry_tool
            if a.mode is None:
                raise ValueError('interferometry requires --mode <sequential_superposition|export_npz|remix_routes|route_overlap|route_evolution|ftpsi_spectrum>')
            opt = read(opt_file) if opt_file else json.loads(opt_raw) if opt_raw else {}
            if not isinstance(opt, dict):
                raise ValueError('--options must be a JSON object')

            def _csv_items(raw_s, cast=str):
                if not raw_s:
                    return None
                return [cast(x.strip()) for x in raw_s.split(',') if x.strip()]

            def _csv_route_items(raw_s):
                if not raw_s:
                    return None
                out_r = []
                for x in raw_s.split(','):
                    xs = x.strip()
                    if not xs:
                        continue
                    out_r.append(int(xs) if xs.isdigit() else xs)
                return out_r

            kw = dict(opt)
            if a.inputs: kw['input_paths'] = _csv_items(a.inputs, str)
            if a.configs: kw['configs'] = _csv_items(a.configs, int)
            if a.amplitudes: kw['amplitudes'] = _csv_items(a.amplitudes, float)
            if a.phases_rad: kw['phase_offsets_rad'] = _csv_items(a.phases_rad, float)
            if a.include_routes: kw['include_routes'] = _csv_route_items(a.include_routes)
            if a.exclude_routes: kw['exclude_routes'] = _csv_route_items(a.exclude_routes)
            if a.detector is not None: kw['detector_id'] = a.detector
            if a.field is not None: kw['field_id'] = a.field
            if a.field_index is not None:
                fi_s = str(a.field_index).strip()
                kw['field_index'] = 'all' if fi_s.lower() == 'all' else int(fi_s)
            if a.wavelength_nm is not None: kw['wavelength_nm'] = a.wavelength_nm
            if a.grid_size is not None: kw['grid_size'] = a.grid_size
            if a.coherence is not None: kw['coherence'] = a.coherence
            if a.superposition_mode is not None: kw['superposition_mode'] = a.superposition_mode
            if a.aperture_mode is not None: kw['aperture_mode'] = a.aperture_mode
            if a.analyzer_angles: kw['analyzer_angles_deg'] = _csv_items(a.analyzer_angles, float)
            if a.agf_dir is not None: kw['agf_dir'] = a.agf_dir
            if a.engine is not None: kw['engine'] = a.engine
            res = analyze_interferometry_tool(
                a.mode,
                input_path=inp_val,
                out_path=out_path,
                out_plot_path=a.out_plot,
                force=force,
                **kw,
            )
            if out_path or a.out_plot:
                print(json.dumps(dict(ok=True, operation='interferometry', data=res), ensure_ascii=True, indent=2, allow_nan=False))
                return 0
            result = res
        elif a.operation == 'auto-focus':
            if not inp_val:
                raise ValueError('Input model JSON required for auto-focus')
            from .agent_tools import auto_focus_detector
            doc = read(inp_val)
            tilt = (0.0, 0.0, 0.0)
            if a.tilt_deg:
                t_raw = a.tilt_deg.strip()
                tilt = tuple(float(v) for v in (json.loads(t_raw) if t_raw.startswith('[') else t_raw.split(',')))
                if len(tilt) != 3:
                    raise ValueError('--tilt-deg expects 3 numbers [rx,ry,rz]')
            foc_res = auto_focus_detector(doc, detector_id=a.detector, defocus_mm=a.defocus_mm, tilt_deg=tilt)
            if out_path:
                out_info = write(out_path, json.dumps(foc_res['model'], ensure_ascii=True, indent=2, allow_nan=False) + '\n', force)
                summary_foc = {k: v for k, v in foc_res.items() if k != 'model'}
                print(json.dumps(dict(ok=True, operation='auto-focus', **summary_foc, outputs=[out_info])))
                return 0
            result = foc_res
        elif a.operation == 'convergence':
            if not inp_val:
                raise ValueError('Input model JSON required for convergence')
            from .interferometry import check_coherent_convergence
            from .postprocess import format_markdown
            doc = read(inp_val)
            opt = read(opt_file) if opt_file else json.loads(opt_raw) if opt_raw else {}
            if not isinstance(opt, dict):
                raise ValueError('--options must be a JSON object')
            ev_steps = [int(x.strip()) for x in a.events.split(',') if x.strip()] if a.events else opt.get('event_steps')
            conv_kwargs = dict(
                detector_id=a.detector or opt.get('detector_id'),
                jones_uv=opt.get('jones_uv'),
                spatial_coherence=a.coherence or opt.get('spatial_coherence', 'coherent'),
                event_steps=ev_steps,
                max_events_cap=int(opt.get('max_events_cap', a.max_events_cap)),
            )
            for tk in ('step_increment', 'tol_power', 'tol_visibility', 'tol_intensity_l2', 'tol_phase_rad', 'auto_scale_max_paths'):
                if tk in opt:
                    conv_kwargs[tk] = opt[tk]
            result = check_coherent_convergence(doc, **conv_kwargs)
            if a.format == 'markdown':
                text_out = format_markdown(result)
                if out_path:
                    print(json.dumps(dict(ok=True, operation='convergence', outputs=[write(out_path, text_out, force)])))
                else:
                    print(text_out, end='')
                return 0
        elif a.operation == 'render':
            if not inp_val:
                raise ValueError('Input model or result JSON required for render')
            target_out = out_path or out_dir
            if not target_out:
                raise ValueError('render requires --out <file.png> or --out-dir <dir>')
            from .render import render_any
            doc = read(inp_val)
            rendered = render_any(doc, target_out, detector_id=a.detector, projection=a.projection, overwrite=force)
            print(json.dumps(dict(ok=True, operation='render', outputs=rendered)))
            return 0
        elif a.operation == 'postprocess':
            if not inp_val:
                raise ValueError('Input result JSON or .npz required')
            from .postprocess import postprocess_result, format_markdown, format_csv
            if inp_val != '-' and str(inp_val).lower().endswith('.npz'):
                from .interferometry import load_interference_npz, summarize_archive
                result = summarize_archive(load_interference_npz(inp_val))
            else:
                doc = read(inp_val)
                result = postprocess_result(doc, detector=a.detector, field=a.field, wavelength_nm=a.wavelength_nm, surface=a.surface, top=a.top)
            fmt = (a.format or ('csv' if out_path and out_path.lower().endswith('.csv') else 'markdown' if out_path and out_path.lower().endswith('.md') else 'json'))
            if fmt in ('markdown', 'csv'):
                text_out = format_markdown(result) if fmt == 'markdown' else format_csv(result)
                if out_path:
                    print(json.dumps(dict(ok=True, operation='postprocess', outputs=[write(out_path, text_out, force)])))
                else:
                    print(text_out, end='')
                return 0
        else:
            if not inp_val:
                raise ValueError('Input JSON required')
            doc = read(inp_val)
            patch_file = getattr(a, 'patch', None)
            set_items = getattr(a, 'set', []) or []
            remove_items = getattr(a, 'remove', []) or []
            changes = read(patch_file) if patch_file else []
            for item in set_items:
                key, sep, value = item.partition('=')
                if not sep:
                    raise ValueError('--set expects /path=value')
                try:
                    value = json.loads(value)
                except ValueError:
                    pass
                changes.append(dict(op='replace', path=key, value=value))
            for rem_path in remove_items:
                changes.append(dict(op='remove', path=rem_path))
            if changes:
                doc = patch(doc, changes)
            if a.operation == 'export':
                if not out_path or not a.kind:
                    raise ValueError('export requires --out and --kind')
                if a.kind == 'interference_npz':
                    from .interferometry import export_interference_npz
                    output = write(out_path, export_interference_npz(doc, detector_id=a.detector), force)
                else:
                    output = write(out_path, export_csv(doc, a.kind), force)
                print(json.dumps(dict(ok=True, operation='export', outputs=[output])))
                return 0
            if a.operation == 'patch':
                result = execute('validate', doc)
            else:
                opt = read(opt_file) if opt_file else json.loads(opt_raw) if opt_raw else {}
                if not isinstance(opt, dict):
                    raise ValueError('--options must be a JSON object')
                for alias, key in (('grid', 'grid_size'), ('iterations', 'max_iterations'), ('method', 'method'), ('warm_start', 'warm_start'), ('field_index', 'field_index'), *[(k,k) for k in ('pupil_scope','pupil_fraction','actuator','surface_id','zernike_terms','zernike_indexing') if a.operation=='compensate']):
                    value = getattr(a, alias, None)
                    if value is None:
                        continue
                    if a.operation != 'compensate':
                        raise ValueError('--' + alias + ' is a compensate option')
                    if key in opt and opt[key] != value:
                        raise ValueError('Conflicting --options and --' + alias)
                    opt[key] = value
                if getattr(a, 'detail', None) is not None:
                    opt['detail'] = a.detail
                if getattr(a, 'detector', None) is not None:
                    opt['detector_id'] = a.detector
                if getattr(a, 'plane', None) is not None:
                    opt['stop_after'] = a.plane
                if getattr(a, 'coherence', None) is not None:
                    opt['spatial_coherence'] = a.coherence
                progress = (lambda row: print(json.dumps(dict(progress=row)), file=sys.stderr, flush=True)) if getattr(a, 'progress', False) else None
                timeout_ms = getattr(a, 'timeout_ms', 300000)
                result = (
                    calculation(a.operation, doc, opt, timeout_ms, progress)
                    if a.operation in ('trace', 'scan', 'wave', 'performance', 'analyze', 'compensate')
                    else execute(a.operation, doc, opt, progress)
                )

        text = lambda data: json.dumps(data, ensure_ascii=True, indent=2, allow_nan=False) + '\n'
        if out_dir:
            directory = Path(out_dir)
            payloads = {}
            det_id = getattr(a, 'detector', None)
            do_plot = bool(getattr(a, 'plot', False))
            proj = getattr(a, 'projection', 'auto')
            if a.operation in ('trace',):
                payloads = {'result.json': text(result), 'detectors.csv': export_csv(result, 'detectors')}
                if 'hits' in result or 'detector_hits' in result.get('results', {}):
                    payloads['hits.csv'] = export_csv(result, 'hits')
                if 'paths' in result or 'rays' in result.get('results', {}):
                    payloads['rays.csv'] = export_csv(result, 'rays')
                if any('pixel_power' in row for row in result.get('interference', [])):
                    payloads['interference.csv'] = export_csv(result, 'interference')
                    from .interferometry import export_interference_npz
                    payloads['interference_fields.npz'] = export_interference_npz(result, detector_id=det_id)
            elif a.operation == 'scan':
                payloads = {'scan.json': text(result), 'scan.csv': export_csv(result, 'scan')}
            elif a.operation == 'wave':
                payloads = {'wave.json': text(result)}
                if 'field' in result:
                    payloads['field.csv'] = export_csv(result, 'field')
            else:
                payloads = {'result.json': text(result)}
            planned_files = [directory / n for n in payloads]
            if do_plot:
                from .render import planned_render_paths, render_any
                planned_files.extend(planned_render_paths(result, directory, detector_id=det_id))
            if not force and any(fp.exists() for fp in planned_files):
                existing = [str(fp) for fp in planned_files if fp.exists()]
                raise FileExistsError('Output exists; use --force: ' + ', '.join(existing))
            outputs = [write(directory / n, v, force) for n, v in payloads.items()]
            if do_plot:
                outputs.extend(render_any(result, directory, detector_id=det_id, projection=proj, overwrite=force))
            print(json.dumps(dict(ok=True, operation=a.operation, outputs=outputs)))
            return 0
        if out_path:
            value = doc if a.operation == 'patch' else result.get('model', result.get('scene', result)) if a.operation == 'validate' else result
            payload = export_csv(result, 'scan') if a.operation == 'scan' and out_path.lower().endswith('.csv') else text(value)
            output = write(out_path, payload, force)
            print(json.dumps(dict(ok=True, operation=a.operation, outputs=[output])))
        else:
            if getattr(a, 'compact', False) and a.operation != 'capabilities':
                print(text(dict(ok=True, data=compact_stdout_summary(a.operation, result))))
            else:
                serialized = text(dict(ok=True, data=result))
                max_kb = getattr(a, 'max_stdout_kb', None)
                if max_kb is not None and max_kb > 0 and len(serialized.encode('utf-8')) > max_kb * 1024:
                    print(text(dict(
                        ok=True,
                        truncated=True,
                        stdout_bytes=len(serialized.encode('utf-8')),
                        hint='Full JSON exceeded --max-stdout-kb; pass --out <file.json> or --out-dir <dir> to write full data to disk.',
                        data=compact_stdout_summary(a.operation, result),
                    )))
                else:
                    print(serialized)
        return 0
    except (ValueError, TypeError, KeyError, OSError, ImportError) as exc:
        from .agent_tools import diagnose_cli_error
        print(json.dumps(dict(ok=False, error=diagnose_cli_error(exc, doc if isinstance(doc, dict) else None)), ensure_ascii=True), file=sys.stderr)
        return 3 if isinstance(exc, OSError) else 2
