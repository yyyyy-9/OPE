"""Reusable reviewed-table / native Zemax / OPE conversion commands."""
import argparse
import json
import math
from pathlib import Path
from .exchange_publish import prepare_zmx_export, publish_zmx
from .interchange import validate,from_reviewed_table,to_ope,from_ope,decimal


def load(file):return json.loads(Path(file).read_text(encoding='utf-8-sig'))


def save(file,value,force=False):
    from .api_cli import write
    return write(file,json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',force)


def _auto_model_defaults(ex, *, launch_z_mm=None, beam_diameter_mm=None, cone_half_angle_rad=None):
    finite = ex['rows'][0]['thickness_mm'] is not None
    if finite:
        if cone_half_angle_rad is None:
            ap_t = ex['configuration'].get('aperture_type')
            if ap_t == 'ObjectSpaceNA':
                na = float(ex['configuration']['aperture_value'])
                n0 = float(ex['rows'][0]['indices_after'][0])
                cone_half_angle_rad = math.asin(min(0.99, max(1e-4, na / max(n0, 1.0))))
            else:
                t0 = max(1e-3, abs(float(ex['rows'][0]['thickness_mm'])))
                sd1 = max(0.5, float(ex['rows'][1]['semi_diameter_mm']))
                cone_half_angle_rad = math.atan2(sd1, t0)
    else:
        if launch_z_mm is None:
            r1 = float(ex['rows'][1]['radius_mm'])
            sd1 = float(ex['rows'][1]['semi_diameter_mm'])
            min_sag = -abs(sd1 * sd1 / r1) if r1 < 0 else 0.0
            launch_z_mm = min(-10.0, min_sag - 10.0)
        if beam_diameter_mm is None:
            ap_t = ex['configuration'].get('aperture_type')
            if ap_t == 'EntrancePupilDiameter' and float(ex['configuration']['aperture_value']) > 0:
                beam_diameter_mm = float(ex['configuration']['aperture_value'])
            elif float(ex['rows'][1]['semi_diameter_mm']) > 0:
                beam_diameter_mm = 2.0 * float(ex['rows'][1]['semi_diameter_mm'])
            elif ap_t == 'FloatByStopSize' and float(ex['configuration']['aperture_value']) > 0:
                beam_diameter_mm = 2.0 * float(ex['configuration']['aperture_value'])
            else:
                beam_diameter_mm = 1.0
    return dict(launch_z_mm=launch_z_mm, beam_diameter_mm=beam_diameter_mm, cone_half_angle_rad=cone_half_angle_rad)


def _run_extract_zemax(input_path, *, engine='auto', agf_dir=None, **kw):
    from .zemax_file import extract_zmx_text
    if engine == 'text':
        return extract_zmx_text(input_path, config=kw.get('config'), agf_dir=agf_dir)
    from .zemax import run_native
    if engine == 'native':
        return run_native('extract', input_path, **kw)['exchange']
    try:
        return run_native('extract', input_path, **kw)['exchange']
    except (FileNotFoundError, RuntimeError, ValueError, OSError):
        return extract_zmx_text(input_path, config=kw.get('config'), agf_dir=agf_dir)


def _has_extended_surfaces(ex):
    return any(isinstance(r.get('ope_surface_extension'), dict) for r in ex.get('rows', []))


def _run_build_zemax(out_path, ex, *, engine='auto', agf_dir=None, **kw):
    from .zemax_file import build_zmx_text
    prepared = prepare_zmx_export(ex)
    has_ext = _has_extended_surfaces(prepared.prescription)
    if has_ext and engine == 'native':
        raise ValueError(
            'Native ZOS-API builder currently supports Standard and EvenAsphere surfaces only; '
            'use --engine text or --engine auto to export DGRATING / FZERNIKE / SZERNIKE / cylindrical TOROIDAL surfaces.'
        )
    if engine == 'text' or has_ext:
        return build_zmx_text(prepared, out_path, agf_dir=agf_dir)
    from .zemax import run_native
    if engine == 'native':
        return run_native('build', out_path, exchange=prepared, **kw)
    try:
        return run_native('build', out_path, exchange=prepared, **kw)
    except (FileNotFoundError, RuntimeError, ValueError, OSError):
        return build_zmx_text(prepared, out_path, agf_dir=agf_dir)


def capabilities():
    return dict(schema='ope-exchange-capabilities-v1',
        engines=['auto (ZOS-API when available, automatic license-free pure-Python .zmx+.AGF fallback; auto-routes extended surfaces to pure-Python writer)', 'native (OpticStudio ZOS-API)', 'text (license-free pure-Python .zmx+.AGF)'],
        coating_transfer=dict(exports='Per-surface canonical COAT tokens, R/T/A changes, layer stacks, explicit phase losses, conflicting built-in labels, and embedded ZMX NOTE provenance (no sidecars)',
                              strict='ope-to-zmx --strict and export-zemax --strict reject lossy, conflicting, or non-default-COATING.DAT definitions',
                              imports='Default OpticStudio COATING.DAT tokens (AR, I.0, I.05, I.50, I.95, I.98, I.99, I.995, I.99999999) activate by default; unregistered tokens stay unresolved/inactive; --no-zmx-coatings retains metadata only'),
        direct_commands=['inspect-zmx', 'split-configs', 'strip-ignored', 'zmx-to-ope', 'zmx-to-nonseq', 'ope-to-zmx', 'ope-to-zmx-nsc'],
        from_ope=['ope-optical-model-v1','ope-optical-project-v1','ope-sequential-document-v1'],
        project_selection='active_model_id',legacy_system_schema='ope-sequential-v1',
        to_ope_formats=['model','project','legacy'],default_to_ope_format='legacy',
        geometry='Bidirectional Sequential Standard / EvenAsphere (to r16) / DGRATING / FZERNIKE / SZERNIKE / cylindrical TOROIDAL + default COATING.DAT COAT (AR, I.0..I.99999999) + embedded NOTE loss provenance, 3D CoordinateBreaks, inline SCBD, Coordinate Return, tilts/decenters, MIRRORs, ignored rows (with dedicated split-configs -> strip-ignored standalone .zmx cleanup pipeline), multi-config (MCE: IGNR, THIC, CRVT/CURV, CONN/CONI, PRAM/PARM, SDIA/APMX/APMN, GLSS, COTN, EDVA, WAVE, WLWT, PRWV, XFIE, YFIE, FWGT, APER, STPS, AFOC, TEMP, PRES), zmx-to-nonseq physical merge (accepts multi-config .zmx or pre-split single-config .zmx list; behind_source / cavity_tap / cavity_inline + ar_upstream + per-face coatings), generic OPE -> native Zemax MODE NSC export (ope-to-zmx-nsc: auto-paired StandardLens/EvenAsphereLens/analytical Cylinder2Volume wedges, mirrors, transparent FrontOnly/Polarization-aware DetectorRectangle, optional INSCRayTrace & .ZRD route audit), curved image planes, and signed virtual propagation',
        ignored_row_replay=['Standard','EvenAspheric (r2 through r16 retained on dormant rows)','CoordinateBreak (decenters, tilts and order)'],
        fields=['Finite point objects -> ObjectHeight','Collimated beams -> Angle'],
        required_export=['Sequential mode','Interior analysis.stop_id or --stop-id','Final detector'],
        required_model_import=dict(finite_object=['--cone-half-angle-rad (auto-inferred in zmx-to-ope)'],infinite_object=['--launch-z-mm','--beam-diameter-mm (auto-inferred in zmx-to-ope)'],multiple_wavelengths=['--wavelength-nm OR --all-wavelengths (model: combined spectrum; project: separate snapshots)']),
        unsupported=['Nonsequential branch trees (use split-configs + zmx-to-nonseq for multi-config interferometers)','DOE / binary phase / MLA / diffuser / FP','Nonzero r2 even-asphere term','Decentered apertures on curved surfaces'],
        scope='General bidirectional sequential prescription exchange including license-free pure-Python .zmx+.AGF mode, multi-config splitting into clean single-config .zmx files with ignored-surface stripping, multi-config physical non-sequential merging, read-only ZMX inspection, and optional ZOS-API verification.',
        guide='docs/AGENT_QUICKSTART.md',reference='docs/PRINCIPLES.md')


_EXCHANGE_DESCS = {
    'capabilities': 'Machine-readable inputs, required settings and supported Zemax conversion scope',
    'inspect-zmx': 'Read-only inspection of .zmx configs, surfaces, MCE operands, glasses, and convertibility',
    'split-configs': 'Split a multi-config .zmx into independent single-config .zmx files (strips ignored surfaces by default)',
    'strip-ignored': 'Remove ignored (HIDE/IGNR) surfaces from a single-config .zmx file',
    'review-table': 'Convert a reviewed prescription table JSON into an exchange document',
    'validate': 'Validate an exchange JSON document',
    'to-ope': 'Convert an exchange JSON document into an OPE model/project/legacy JSON',
    'from-ope': 'Convert an OPE sequential model/project JSON into an exchange JSON document',
    'import-zemax': 'Extract a .zmx file into an intermediate exchange JSON document',
    'export-zemax': 'Build a .zmx file from an intermediate exchange JSON document',
    'zmx-to-ope': 'Convert a .zmx file directly into an OPE sequential model/project with DIAM=0 healing and geometry audit',
    'zmx-to-nonseq': 'Merge multi-config .zmx (or split single-config .zmx list) into one physical non-sequential OPE model',
    'ope-to-zmx': 'Export an OPE sequential model/project directly to .zmx (supports --strict coating gate and MFE passthrough)',
    'ope-to-zmx-nsc': 'Export an OPE non-sequential (or sequential) model to native OpticStudio MODE NSC .zmx (or portable ope-zmx-nsc-spec-v1 JSON with --spec-only)',
    'compare': 'Compare OPE vs native OpticStudio ZOS-API ray-by-ray (requires OpticStudio)',
    'recheck': 'Recheck an existing ZOS-API comparison reference artifact without OpticStudio',
}


def build_parser():
    """Build AgentArgumentParser subparsers for `ope-optics exchange` (shared by CLI and `schema`)."""
    from .cli_schema import AgentArgumentParser

    p = AgentArgumentParser(
        prog='ope-optics exchange',
        description='General sequential model/project and Zemax prescription interchange (supports license-free --engine text and ZOS-API --engine native/auto).',
    )
    sub = p.add_subparsers(dest='command', required=True)
    subs = {}

    a = sub.add_parser('capabilities', help=_EXCHANGE_DESCS['capabilities'], description=_EXCHANGE_DESCS['capabilities'])
    a.add_argument('--out', help='Optional JSON output path')
    a.add_argument('--force', action='store_true', help='Replace existing output files')
    subs['capabilities'] = a

    for command in ('inspect-zmx', 'split-configs', 'strip-ignored', 'review-table', 'validate', 'to-ope', 'from-ope', 'import-zemax', 'export-zemax', 'zmx-to-ope', 'zmx-to-nonseq', 'ope-to-zmx', 'ope-to-zmx-nsc', 'compare', 'recheck'):
        desc = _EXCHANGE_DESCS[command]
        a = sub.add_parser(command, help=desc, description=desc)
        subs[command] = a
        a.add_argument('input', nargs='?', help='Input .zmx or JSON path (also accepted via --input)')
        a.add_argument('--input', dest='input_flag', help='Named alias for positional input path')
        if command not in ('validate', 'inspect-zmx', 'split-configs'):
            a.add_argument('--out', required=True, help='Output file path')
            a.add_argument('--force', action='store_true', help='Replace existing output files')
        elif command == 'inspect-zmx':
            a.add_argument('--out', help='Optional JSON output path')
            a.add_argument('--force', action='store_true', help='Replace existing output files')
        elif command == 'split-configs':
            a.add_argument('--out-dir', required=True, help='Output directory for independent single-config .zmx files and split manifest')
            a.add_argument('--configs', help='Comma-separated 1-based Zemax config indices to export (default: all configs)')
            a.add_argument('--keep-ignored', action='store_true', help='Retain ignored surfaces (HIDE/IGNR) instead of stripping them')
            a.add_argument('--keep-raw', action='store_true', help='Save BOTH Stage-1 raw single-config (*_cfgN_raw.zmx) and Stage-2 stripped (*_cfgN.zmx) files')
            a.add_argument('--force', action='store_true', help='Replace existing output files')
        if command in ('to-ope', 'from-ope', 'export-zemax', 'zmx-to-ope', 'ope-to-zmx'):
            a.add_argument('--wavelength-nm', type=float, help='Single wavelength (nm) to select')
        if command in ('from-ope', 'ope-to-zmx'):
            a.add_argument('--stop-id', help='Interior physical surface ID; overrides analysis.stop_id')
            a.add_argument('--allow-extended', action='store_true', help='Allow exporting DGRATING / FZERNIKE / SZERNIKE / cylindrical TOROIDAL extended surfaces')
        if command in ('ope-to-zmx', 'export-zemax', 'ope-to-zmx-nsc'):
            a.add_argument('--strict', '--strict-coatings', action='store_true', help='Require represented coating physics at every surface before publishing')
        if command in ('to-ope', 'zmx-to-ope'):
            a.add_argument('--no-zmx-coatings', action='store_true', help='Keep coating names as metadata only')
            a.add_argument('--format', choices=('model', 'project', 'legacy'), default='model' if command == 'zmx-to-ope' else 'legacy', help='Use model/project for the current workbench; legacy preserves old scripts')
            a.add_argument('--launch-z-mm', type=float, help='Infinite-object launch Z in exchange coordinates, before first vertex')
            a.add_argument('--cone-half-angle-rad', type=float, help='Finite-object launch cone for model/project import')
            a.add_argument('--beam-diameter-mm', type=float, help='Infinite-object collimated beam diameter for model/project import')
            a.add_argument('--all-wavelengths', action='store_true', help='Use one dispersive model with --format model, or separate snapshots with --format project')
        if command in ('import-zemax', 'export-zemax', 'zmx-to-ope', 'zmx-to-nonseq', 'ope-to-zmx', 'ope-to-zmx-nsc', 'compare'):
            a.add_argument('--install', type=Path, help='OpticStudio installation path (native engine)')
            a.add_argument('--cache', type=Path, help='ZOS-API bridge cache directory (native engine)')
        if command == 'ope-to-zmx-nsc':
            a.add_argument('--spec-only', action='store_true', help='Write portable pure-Python ope-zmx-nsc-spec-v1 JSON without invoking OpticStudio')
            a.add_argument('--trace', action='store_true', help='Run native INSCRayTrace after building the NSC .zmx')
            a.add_argument('--zrd-summary', action='store_true', help='Save & summarize top returning .ZRD ray routes (implies --trace)')
            a.add_argument('--detector-csv-dir', type=Path, help='Optional directory to export coherent/incoherent detector CSV matrices (implies --trace)')
            a.add_argument('--analysis-rays', type=int, default=100000, help='NSC source NumberOfAnalysisRays')
            a.add_argument('--layout-rays', type=int, default=21, help='NSC source NumberOfLayoutRays')
            a.add_argument('--wave-number', type=int, default=1, help='1-based source wavelength index')
            a.add_argument('--source-shape', choices=('rectangle', 'ellipse'), help='Override NSC source aperture shape')
            a.add_argument('--source-half-width-mm', type=float, help='Override NSC source X/Y half-width (mm)')
            a.add_argument('--source-half-height-mm', type=float, help='Override NSC source Y half-width (mm)')
            a.add_argument('--detector-half-width-mm', type=float, help='Override DetectorRectangle X/Y half-width (mm)')
            a.add_argument('--detector-half-height-mm', type=float, help='Override DetectorRectangle Y half-width (mm)')
            a.add_argument('--detector-pixels', type=int, help='Override DetectorRectangle pixel count per axis')
            a.add_argument('--detector-polarization', type=int, choices=(0, 1, 2, 3), help='Override DetectorRectangle Polarization flag (auto-selected from Jones vector by default)')
            a.add_argument('--min-relative-intensity', type=float, help='Override NSC MinimumRelativeRayIntensity')
        if command in ('inspect-zmx', 'split-configs', 'strip-ignored', 'import-zemax', 'export-zemax', 'zmx-to-ope', 'zmx-to-nonseq', 'ope-to-zmx'):
            a.add_argument('--engine', choices=('auto', 'native', 'text'), default='text' if command in ('inspect-zmx', 'split-configs', 'strip-ignored') else 'auto', help='ZMX backend: auto (ZOS-API with pure-Python fallback), native (ZOS-API), or text (license-free pure Python)')
            a.add_argument('--agf-dir', type=Path, help='Optional directory containing .AGF glass catalogs for --engine text')
        if command in ('strip-ignored', 'import-zemax', 'zmx-to-ope', 'compare'):
            a.add_argument('--config', type=int, help='1-based Zemax multi-configuration (MCE) index')
        if command == 'zmx-to-nonseq':
            a.add_argument('--inputs', help='Comma-separated paths to already-split single-config .zmx files (alternative to single multi-config input)')
            a.add_argument('--configs', help='Comma-separated 1-based Zemax config indices to merge (default: all configs)')
            a.add_argument('--detector-placement', choices=('behind_source', 'cavity_tap', 'cavity_inline'), default='behind_source', help='One-sided return detector placement (cavity_inline uses lossless direction_filter=backward monitor)')
            a.add_argument('--detector-offset-mm', type=float, default=10.0, help='Return detector axial offset (mm)')
            a.add_argument('--detector-pixels', type=int, default=64, help='Return detector pixel count per axis')
            a.add_argument('--max-events', type=int, default=16, help='Non-sequential max_events limit')
            a.add_argument('--exclude-surfaces', help='Comma-separated surface IDs to exclude from merged physical model')
            a.add_argument('--reflectances', help='JSON object mapping planar mirror surface IDs to custom reflectance in [0, 1]')
            a.add_argument('--ar-upstream', action='store_true', help='Apply ideal_ar coating to refractive interfaces upstream of the cavity')
            a.add_argument('--surface-coatings', help='JSON object mapping surface IDs to OPE coating dicts or standard Zemax COAT tokens (e.g. I.50, I.95, AR, ideal_ar)')
            a.add_argument('--no-zmx-coatings', action='store_true', help='Disable automatic mapping of .zmx COAT lines onto physical surfaces')
            a.add_argument('--include-conflicting-mirrors', action='store_true', help='Keep conflicting placeholder mirrors instead of merging')
        if command == 'compare':
            a.add_argument('--grid', type=int, default=9, help='Pupil grid size')
            a.add_argument('--fraction', type=float, default=.95, help='Pupil fill fraction')
            a.add_argument('--rim', type=int, default=16, help='Rim sample count')
            a.add_argument('--wave', type=int, default=1, help='1-based wavelength index')
    return p, subs


def main(argv=None):
    from .cli_schema import resolve_input_arg

    p, _ = build_parser()
    args = p.parse_args(argv)
    if args.command != 'capabilities':
        args.input = resolve_input_arg(
            args,
            required=(args.command != 'zmx-to-nonseq'),
            command_name=f'exchange {args.command}',
            allow_empty_when=bool(getattr(args, 'inputs', None)),
        )
    if getattr(args,'out',None):
        target=Path(args.out);targets=[target]
        if args.command in ('compare','recheck'):targets.extend(target.with_suffix(s)for s in ('.exchange.json','.ope.json','.npz'))
        if not args.force and any(t.exists()for t in targets):raise FileExistsError('Output exists; use --force: '+str(next(t for t in targets if t.exists())))
    if args.command=='capabilities':
        result=capabilities()
        if args.out:save(args.out,result,args.force)
        else:print(json.dumps(result,ensure_ascii=False,indent=2))
        return 0
    if args.command=='inspect-zmx':
        from .zemax_file import inspect_zmx_summary
        result=inspect_zmx_summary(args.input,agf_dir=args.agf_dir,engine=args.engine)
        if args.out:
            save(args.out,result,args.force)
            print(json.dumps(dict(ok=True,output=str(args.out),total_configs=result.get('total_configs'),convertible=result.get('convertible')),ensure_ascii=False))
        else:
            print(json.dumps(result,ensure_ascii=False,indent=2))
        return 0
    if args.command=='split-configs':
        from .zemax_file import split_zmx_configs
        cfg_list=[int(x.strip()) for x in args.configs.split(',') if x.strip()] if args.configs else None
        result=split_zmx_configs(
            args.input,
            args.out_dir,
            configs=cfg_list,
            strip_ignored=not bool(args.keep_ignored),
            keep_raw=bool(args.keep_raw),
            agf_dir=args.agf_dir,
            engine=args.engine,
            force=bool(args.force),
        )
        print(json.dumps(dict(ok=True,**result),ensure_ascii=False))
        return 0
    if args.command=='strip-ignored':
        from .zemax_file import strip_ignored_zmx_surfaces
        result=strip_ignored_zmx_surfaces(
            args.input,
            args.out,
            config=args.config,
            agf_dir=args.agf_dir,
            engine=args.engine,
            force=bool(args.force),
        )
        print(json.dumps(dict(ok=True,**result),ensure_ascii=False))
        return 0
    if args.command=='review-table':result=from_reviewed_table(args.input)
    elif args.command=='validate':
        from .exchange_coatings import exchange_report
        ex=validate(load(args.input))
        print(json.dumps(dict(ok=True,rows=len(ex['rows']),wavelengths=ex['wavelengths_nm'],coating_transfer=exchange_report(ex))))
        return 0
    elif args.command=='to-ope':
        if args.format=='legacy':
            if args.all_wavelengths:raise ValueError('--all-wavelengths requires --format model or project')
            result=to_ope(load(args.input),args.wavelength_nm,args.launch_z_mm)
        else:
            from .exchange_model import to_model

            result=to_model(load(args.input),wavelength_nm=args.wavelength_nm,launch_z_mm=args.launch_z_mm,
                            cone_half_angle_rad=args.cone_half_angle_rad,beam_diameter_mm=args.beam_diameter_mm,
                            apply_zmx_coatings=not args.no_zmx_coatings,all_wavelengths=args.all_wavelengths and args.format=='project',polychromatic=args.all_wavelengths and args.format=='model')
            if args.format=='project' and result.get('schema')!='ope-optical-project-v1':
                result=dict(schema='ope-optical-project-v1',name=result['name'],active_model_id=result['id'],models=[result])
    elif args.command=='from-ope':result=from_ope(load(args.input),wavelength_nm=args.wavelength_nm,stop_id=args.stop_id,allow_extended=bool(args.allow_extended))
    elif args.command=='zmx-to-ope':
        kw={k:getattr(args,k) for k in ('install','cache','config') if getattr(args,k,None) is not None}
        ex=_run_extract_zemax(args.input,engine=args.engine,agf_dir=args.agf_dir,**kw)
        defaults=_auto_model_defaults(ex,launch_z_mm=args.launch_z_mm,beam_diameter_mm=args.beam_diameter_mm,cone_half_angle_rad=args.cone_half_angle_rad)
        geo_summary=None
        if args.format=='legacy':
            result=to_ope(ex,args.wavelength_nm,defaults['launch_z_mm'])
        else:
            from .agent_tools import _audit_normalized_model
            from .exchange_model import to_model
            use_all = bool(args.all_wavelengths or (args.wavelength_nm is None and len(ex['wavelengths_nm']) > 1))
            result=to_model(ex,wavelength_nm=args.wavelength_nm,launch_z_mm=defaults['launch_z_mm'],
                            cone_half_angle_rad=defaults['cone_half_angle_rad'],beam_diameter_mm=defaults['beam_diameter_mm'],
                            apply_zmx_coatings=not args.no_zmx_coatings,all_wavelengths=use_all and args.format=='project',polychromatic=use_all and args.format=='model')
            if args.format=='project' and result.get('schema')!='ope-optical-project-v1':
                result=dict(schema='ope-optical-project-v1',name=result['name'],active_model_id=result['id'],models=[result])
            if result.get('schema')=='ope-optical-project-v1':
                for m_item in result.get('models',[]):
                    m_item.setdefault('metadata',{})['geometry_audit']=_audit_normalized_model(m_item)
                act_m=next((m_item for m_item in result['models'] if m_item['id']==result.get('active_model_id')),result['models'][0])
                aud=act_m['metadata']['geometry_audit']
            else:
                aud=_audit_normalized_model(result)
                result.setdefault('metadata',{})['geometry_audit']=aud
            geo_summary=dict(
                status=aud['status'],
                chief_ray_reached_detector=aud.get('chief_ray_reached_detector'),
                findings_count=len(aud.get('findings',[])),
                findings=[dict(severity=f['severity'],code=f['code'],surface_id=f['surface_id'],message=f['message']) for f in aud.get('findings',[])],
            )
        save(args.out,result,args.force)
        out_msg=dict(ok=True,output=str(args.out),configuration=ex.get('source',{}).get('configuration'))
        if args.format != 'legacy':
            active = result['models'][0] if result.get('models') else result
            out_msg['coating_transfer'] = active['metadata']['coating_transfer']
            if active['metadata'].get('aperture_healing'):
                out_msg['aperture_healing'] = active['metadata']['aperture_healing']
        if geo_summary is not None:
            out_msg['geometry_audit']=geo_summary
        print(json.dumps(out_msg,ensure_ascii=False));return 0
    elif args.command=='zmx-to-nonseq':
        from .zemax_file import merge_zmx_configs_to_nonseq
        cfg_list=[int(x.strip()) for x in args.configs.split(',') if x.strip()] if args.configs else None
        excl_list=[x.strip() for x in args.exclude_surfaces.split(',') if x.strip()] if args.exclude_surfaces else None
        refl_dict=json.loads(args.reflectances) if args.reflectances else None
        coat_dict=json.loads(args.surface_coatings) if args.surface_coatings else None
        if args.inputs:
            src_arg=[x.strip() for x in args.inputs.split(',') if x.strip()]
        elif args.input:
            src_arg=args.input
        else:
            raise ValueError('zmx-to-nonseq requires a multi-config .zmx input or --inputs <cfg1.zmx,cfg2.zmx,...>')
        result=merge_zmx_configs_to_nonseq(
            src_arg,
            configs=cfg_list,
            agf_dir=args.agf_dir,
            engine=args.engine,
            detector_placement=args.detector_placement,
            detector_offset_mm=args.detector_offset_mm,
            detector_pixels=args.detector_pixels,
            max_events=args.max_events,
            exclude_surface_ids=excl_list,
            include_conflicting_mirrors=bool(args.include_conflicting_mirrors),
            surface_reflectances=refl_dict,
            ar_upstream=bool(args.ar_upstream),
            surface_coatings=coat_dict,
            apply_zmx_coatings=not bool(args.no_zmx_coatings),
        )
        save(args.out,result,args.force)
        aud=result.get('metadata',{}).get('geometry_audit',{})
        md=result.get('metadata',{}).get('merge_diagnostics',{})
        print(json.dumps(dict(
            ok=True,
            output=str(args.out),
            mode=result.get('mode'),
            elements=len(result.get('elements',[])),
            merge_diagnostics=md,
            geometry_audit=dict(status=aud.get('status'),findings_count=len(aud.get('findings',[]))),
        ),ensure_ascii=False));return 0
    elif args.command=='ope-to-zmx':
        kw={k:getattr(args,k) for k in ('install','cache') if getattr(args,k,None) is not None}
        allow_ext = bool(args.allow_extended or args.engine in ('text', 'auto'))
        ex=from_ope(load(args.input),wavelength_nm=args.wavelength_nm,stop_id=args.stop_id,allow_extended=allow_ext)
        return _publish_command(args, ex, kw)
    elif args.command=='ope-to-zmx-nsc':
        from .zmx_nsc import compile_ope_to_nsc_spec, export_ope_to_zmx_nsc
        doc = load(args.input)
        src_hw = args.source_half_width_mm
        src_hh = args.source_half_height_mm if args.source_half_height_mm is not None else src_hw
        det_hw = args.detector_half_width_mm
        det_hh = args.detector_half_height_mm if args.detector_half_height_mm is not None else det_hw
        spec_kw = dict(
            analysis_rays=args.analysis_rays,
            layout_rays=args.layout_rays,
            wave_number=args.wave_number,
            source_shape=args.source_shape,
            source_half_width_mm=src_hw,
            source_half_height_mm=src_hh,
            detector_half_width_mm=det_hw,
            detector_half_height_mm=det_hh,
            detector_pixels=args.detector_pixels,
            detector_polarization=args.detector_polarization,
            min_relative_intensity=args.min_relative_intensity,
            strict=bool(args.strict),
        )
        if args.spec_only:
            spec = compile_ope_to_nsc_spec(doc, **spec_kw)
            save(args.out, spec, args.force)
            print(json.dumps(dict(ok=True, output=str(args.out), schema=spec['schema'], objects=len(spec['objects']), warnings=spec['warnings']), ensure_ascii=False))
            return 0
        res = export_ope_to_zmx_nsc(
            doc,
            args.out,
            trace=bool(args.trace),
            zrd_summary=bool(args.zrd_summary),
            detector_csv_dir=args.detector_csv_dir,
            install=args.install,
            cache=args.cache,
            force=bool(args.force),
            **spec_kw,
        )
        summary = {k: res[k] for k in ('path', 'engine', 'saved_model_reopen_checked', 'objects_count', 'coating_transfer', 'warnings') if k in res}
        if res.get('ray_trace'):
            summary['ray_trace'] = res['ray_trace']
            summary['detectors'] = res['detectors']
        if res.get('zrd_routes'):
            summary['zrd_routes'] = dict(
                launched_rays=res['zrd_routes']['launched_rays'],
                total_routes=res['zrd_routes']['total_routes'],
                total_detected_power=res['zrd_routes']['total_detected_power'],
                top_routes=res['zrd_routes']['routes'][:10],
            )
        print(json.dumps(dict(ok=True, **summary), ensure_ascii=False))
        return 0
    else:
        from .zemax import compare
        kw={k:getattr(args,k) for k in ('install','cache','config') if getattr(args,k,None) is not None}
        if args.command in ('compare','recheck'):
            if args.command=='compare':result=compare(args.input,out=args.out,grid=args.grid,fraction=args.fraction,rim=args.rim,wave=args.wave,**kw)
            else:result=compare(None,out=args.out,reference=args.input)
            print(json.dumps({k:result[k] for k in ('status','source_rays','accepted','acceptance_mismatches','max_position_mm','max_direction','max_opl_mm')}))
            return 0 if result['status']=='PASS' else 3
        if args.command=='import-zemax':
            result=_run_extract_zemax(args.input,engine=args.engine,agf_dir=args.agf_dir,**kw)
        else:
            ex=validate(load(args.input))
            if args.wavelength_nm is not None:
                selected=next((i for i,x in enumerate(ex['wavelengths_nm']) if abs(float(x)-args.wavelength_nm)<1e-8),None)
                if selected is None:raise ValueError('Selected wavelength was not sampled')
                ex['metadata']=dict(ex.get('metadata',{}),selected_wavelength_nm=args.wavelength_nm)
                ex['wavelengths_nm']=[ex['wavelengths_nm'][selected]]
                for key in ('native_wavelength_weights','wavelength_weights'):
                    if key in ex['metadata']:ex['metadata'][key]=[ex['metadata'][key][selected]]
                ex['metadata']['native_primary_wavelength_index']=1
                for r in ex['rows']:r['indices_after']=[r['indices_after'][selected]]
            return _publish_command(args, ex, kw)
    save(args.out,result,args.force)
    print(json.dumps(dict(ok=True,output=str(args.out)),ensure_ascii=False));return 0


def _publish_command(args, exchange, options):
    from .exchange_coatings import CoatingTransferError
    try:
        built = publish_zmx(args.out, exchange, _run_build_zemax, engine=args.engine, agf_dir=args.agf_dir,
                            strict=args.strict, force=args.force, **options)
    except CoatingTransferError as error:
        print(json.dumps(dict(ok=False, code='COATING_TRANSFER_LOSS', error=str(error), coating_transfer=error.report)))
        return 2
    payload = dict(
        ok=True,
        model=str(args.out),
        engine=built.get('engine', 'zosapi-native'),
        saved_reopened_checked=built['saved_model_reopen_checked'],
        coating_transfer=built['coating_transfer'],
    )
    if 'merit_function_transfer' in built:
        payload['merit_function_transfer'] = built['merit_function_transfer']
    print(json.dumps(payload))
    return 0
