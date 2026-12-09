"""CPU optical CLI and local workbench service; legacy Node API remains compatible."""
import argparse,json,sys,os
from pathlib import Path
import numpy as np
from . import __version__


_API_COMMANDS = (
    'schema', 'guide', 'capabilities', 'examples', 'validate', 'patch', 'source',
    'add-element', 'auto-focus', 'convergence', 'interferometry', 'audit',
    'geometry', 'trace', 'inspect', 'render', 'postprocess', 'scan', 'wave',
    'export', 'performance', 'analyze', 'compensate',
)


def _emit_cli_error(exc: Exception) -> int:
    from .agent_tools import diagnose_cli_error
    print(json.dumps({'ok': False, 'error': diagnose_cli_error(exc)}, ensure_ascii=True), file=sys.stderr)
    return 3 if isinstance(exc, OSError) else 2


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'mcp':
        from .mcp_server import main as mcp_main
        return mcp_main(argv[1:])
    if argv and argv[0] in _API_COMMANDS:
        from .api_cli import main as scene_main
        return scene_main(argv)
    # Forward nested options (including --help) before argparse interprets them
    # as options of the legacy top-level parser.
    if argv and argv[0] in ('exchange', 'response', 'selfcheck'):
        try:
            if argv[0] == 'exchange':
                from .exchange_cli import main as nested_main
            elif argv[0] == 'selfcheck':
                from .selfcheck import main as nested_main
            else:
                from .response import main as nested_main
            return nested_main(argv[1:])
        except (ValueError, TypeError, ImportError, OSError, KeyError, RuntimeError) as exc:
            return _emit_cli_error(exc)

    from .cli_schema import AgentArgumentParser

    parser = AgentArgumentParser(
        prog='ope-optics',
        description='Optical Path Explorer CLI. Start with: schema <command> | guide --format markdown | capabilities --summary',
        epilog='Model -> Trace -> Postprocess -> Zemax: use `schema <command>` for compact JSON flags, `postprocess <result.json>` for metrics, and `patch --set /elements/@ID/...` for ID-based edits.',
    )
    parser.add_argument('--version', action='version', version=__version__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('selfcheck', add_help=False, help='Analytic, protocol and optional frozen native checks')
    p = sub.add_parser('exchange', add_help=False, help='General Zemax <-> OPE interchange (supports COORDBRK, MIRROR, --config, DIAM=0 healing)')
    p.add_argument('exchange_args', nargs=argparse.REMAINDER)
    p = sub.add_parser('response', add_help=False, help='Fixed-pupil native perturbation and Autograd validation')
    p.add_argument('response_args', nargs=argparse.REMAINDER)
    p = sub.add_parser('serve', help='Local Python API and built TypeScript workspace')
    p.add_argument('--app-root', type=Path, default=Path(os.environ.get('OPE_APP_ROOT', Path.cwd())))
    p.add_argument('--timeout-ms', type=int, default=300000)
    p.add_argument('--port', type=int, default=8765)
    sub.add_parser('mcp', add_help=False, help='Start STDIO Model Context Protocol (MCP) server')
    for command in _API_COMMANDS:
        sub.add_parser(command, add_help=False, help='Unified Python scene/field API; use `' + command + ' --help` or `schema ' + command + '`')
    p = sub.add_parser('trace-sequential'); p.add_argument('scene'); p.add_argument('--backend', choices=['numpy', 'torch'], default='numpy')
    p.add_argument('--samples', type=int, default=1000); p.add_argument('--pupil-radius-mm', type=float, default=1.)
    p.add_argument('--out', required=True)
    p = sub.add_parser('phase-fit-demo'); p.add_argument('--method', choices=['torch-lbfgs', 'scipy-lbfgs'], default='torch-lbfgs')
    p.add_argument('--iterations', type=int, default=60); p.add_argument('--out', required=True)
    p = sub.add_parser('benchmark'); p.add_argument('--rays', type=int, nargs='+', default=[1000, 10000, 100000])
    p.add_argument('--surfaces', type=int, nargs='+', choices=[20, 50], default=[20, 50]); p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--chunk-size', type=int, default=10000); p.add_argument('--threads', type=int, default=1); p.add_argument('--out-dir', required=True)
    try:
        args = parser.parse_args(argv)
        if args.command == 'serve':
            from .service import serve
            serve(args.app_root, args.port, timeout=args.timeout_ms / 1000); return 0
        if args.command == 'exchange':
            from .exchange_cli import main as exchange_main
            return exchange_main(args.exchange_args)
        if args.command == 'benchmark':
            from .benchmark import benchmark, save_benchmark
            result = benchmark(counts=args.rays, surfaces=args.surfaces, repeats=args.repeats, chunk_size=args.chunk_size, threads=args.threads,
                progress=lambda r: print(json.dumps({k: r[k] for k in ['rays', 'surfaces', 'torch_forward_s', 'torch_backward_s']}), file=sys.stderr, flush=True))
            save_benchmark(result, args.out_dir)
            print(json.dumps({'ok': True, 'output': str(Path(args.out_dir)), 'cases': len(result['rows'])})); return 0
        if args.command == 'phase-fit-demo':
            from .examples import inverse_demo
            result = inverse_demo(args.method, max_iterations=args.iterations)
        else:
            from .models import Rays
            from .ope_adapter import from_ope
            from .core import trace
            from .examples import pupil
            from .arrays import Arrays
            doc = json.loads(Path(args.scene).read_text(encoding='utf-8-sig')); system = from_ope(doc)
            scene = doc.get('scene', doc); source = scene['source']
            if 'extended' in source or source.get('kind') != 'finite' or any(source['rotation']) or source.get('divergence_x_mrad', 0) or source.get('divergence_y_mrad', 0):
                raise ValueError('CLI sampler requires an aligned finite collimated source; API accepts explicit rays')
            if not np.isfinite(args.pupil_radius_mm) or args.pupil_radius_mm <= 0:
                raise ValueError('positive pupil radius required')
            rays = Rays.collimated(pupil(args.samples, args.pupil_radius_mm), z_mm=source['position'][2])
            rays.position_mm[:, :2] += source['position'][:2]
            out = trace(system, rays, backend=args.backend); ops = Arrays(args.backend)
            result = {'schema_version': 'ope-trace-v1', 'backend': args.backend + '-cpu-float64', 'sample_mode': 'explicit CLI uniform-area pupil, not GUI source discretization',
                'position_mm': ops.numpy(out.position_mm).tolist(), 'direction': ops.numpy(out.direction).tolist(),
                'opl_mm': ops.numpy(out.opl_mm).tolist(), 'weight': ops.numpy(out.weight).tolist(),
                'valid': ops.numpy(out.valid).tolist(), 'pupil_xy_mm': ops.numpy(out.pupil_xy_mm).tolist(),
                'launched': args.samples, 'received': int(out.valid.sum())}
        target = Path(args.out); target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
        print(json.dumps({'ok': True, 'output': str(target)})); return 0
    except (ValueError, TypeError, ImportError, OSError, KeyError, RuntimeError) as exc:
        return _emit_cli_error(exc)


if __name__=='__main__':sys.exit(main())
