"""Agent-friendly CLI parser, live command schema introspection, and compact stdout helpers."""
from __future__ import annotations

import argparse
import difflib
import re
from typing import Any


class CliUsageError(ValueError):
    """Structured CLI argument / usage error carrying fuzzy flag suggestions."""

    def __init__(
        self,
        message: str,
        *,
        command: str = 'ope-optics',
        suggested_flags: list[str] | None = None,
        valid_flags: list[str] | None = None,
        help_command: str | None = None,
        schema_command: str | None = None,
    ):
        super().__init__(message)
        self.command = command
        self.suggested_flags = list(suggested_flags or [])
        self.valid_flags = list(valid_flags or [])
        self.help_command = help_command
        self.schema_command = schema_command

    def to_error_dict(self) -> dict[str, Any]:
        hint_parts = [f"Invalid CLI arguments for '{self.command}'."]
        if self.suggested_flags:
            hint_parts.append('Did you mean: ' + ', '.join(self.suggested_flags) + '?')
        elif self.valid_flags:
            shown = self.valid_flags[:12]
            suffix = ' ...' if len(self.valid_flags) > 12 else ''
            hint_parts.append('Valid options: ' + ', '.join(shown) + suffix)
        fix_parts = []
        if self.schema_command:
            fix_parts.append(f'Run `{self.schema_command}` (compact JSON)')
        if self.help_command:
            fix_parts.append(f'or `{self.help_command}`')
        out: dict[str, Any] = dict(
            code='CLI_USAGE_ERROR',
            message=str(self),
            command=self.command,
            hint=' '.join(hint_parts),
        )
        if self.suggested_flags:
            out['suggested_flags'] = self.suggested_flags
        if fix_parts:
            out['suggested_fix'] = ' '.join(fix_parts) + ' to inspect accepted arguments.'
        return out


def _collect_parser_candidates(parser: argparse.ArgumentParser) -> tuple[list[str], list[str]]:
    flags: list[str] = []
    subcommands: list[str] = []
    for act in getattr(parser, '_actions', []):
        if act.help is argparse.SUPPRESS:
            continue
        if isinstance(act, argparse._SubParsersAction):
            subcommands.extend(act.choices.keys())
        elif act.option_strings:
            for opt in act.option_strings:
                if opt not in ('-h', '--help') and opt not in flags:
                    flags.append(opt)
    return flags, subcommands


def _prog_to_commands(prog: str) -> tuple[str, str]:
    tokens = prog.split()
    sub_tokens = tokens[1:] if tokens and tokens[0] in ('ope-optics', 'optics.cmd') else tokens
    if sub_tokens:
        cmd_str = ' '.join(sub_tokens)
        return f'optics.cmd {cmd_str} --help', f'optics.cmd schema {cmd_str}'
    return 'optics.cmd --help', 'optics.cmd schema'


class AgentArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that disables ambiguous flag abbreviations and raises structured CliUsageError."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault('allow_abbrev', False)
        self._last_argv: list[str] = []
        super().__init__(*args, **kwargs)

    def parse_args(self, args=None, namespace=None):
        import sys
        self._last_argv = list(sys.argv[1:] if args is None else args)
        return super().parse_args(args, namespace)

    def _active_error_parser(self) -> argparse.ArgumentParser:
        for act in getattr(self, '_actions', []):
            if isinstance(act, argparse._SubParsersAction):
                for tok in self._last_argv:
                    if not tok.startswith('-') and tok in act.choices:
                        return act.choices[tok]
                    if not tok.startswith('-'):
                        break
        return self

    def error(self, message: str):
        target = self._active_error_parser()
        flags, subcommands = _collect_parser_candidates(target)
        suggestions: list[str] = []

        # 1. Unrecognized flags / tokens
        m_unrec = re.search(r'unrecognized arguments:\s*(.+)$', message)
        if m_unrec:
            bad_tokens = m_unrec.group(1).strip().split()
            for tok in bad_tokens:
                if tok.startswith('-'):
                    base_tok = tok.split('=', 1)[0]
                    for cand in difflib.get_close_matches(base_tok, flags, n=3, cutoff=0.45):
                        if cand not in suggestions:
                            suggestions.append(cand)
                elif subcommands:
                    for cand in difflib.get_close_matches(tok, subcommands, n=3, cutoff=0.45):
                        if cand not in suggestions:
                            suggestions.append(cand)

        # 2. Invalid choice (subcommand or enum value)
        m_choice = re.search(r"invalid choice:\s*'([^']+)'", message)
        if m_choice:
            bad_val = m_choice.group(1)
            pool = subcommands[:] if subcommands else []
            m_from = re.search(r'\(choose from ([^)]+)\)', message)
            if m_from:
                pool = [x.strip().strip("'\"") for x in m_from.group(1).split(',') if x.strip()]
            for cand in difflib.get_close_matches(bad_val, pool, n=3, cutoff=0.4):
                if cand not in suggestions:
                    suggestions.append(cand)

        help_cmd, schema_cmd = _prog_to_commands(target.prog)
        raise CliUsageError(
            message,
            command=target.prog,
            suggested_flags=suggestions,
            valid_flags=flags or subcommands,
            help_command=help_cmd,
            schema_command=schema_cmd,
        )


def resolve_input_arg(
    args: argparse.Namespace,
    *,
    required: bool = False,
    command_name: str = '',
    allow_empty_when: bool = False,
) -> str | None:
    """Resolve positional `input`, `--input`, and hidden legacy `--prescription` uniformly."""
    pos = getattr(args, 'input', None)
    flag = getattr(args, 'input_flag', None)
    legacy = getattr(args, 'prescription', None)
    provided = [v for v in (pos, flag, legacy) if v is not None]
    if len(provided) > 1:
        raise ValueError('Specify input positionally OR via --input (or --prescription), not multiple at once.')
    val = provided[0] if provided else None
    if required and not allow_empty_when and not val:
        label = f' for {command_name}' if command_name else ''
        raise ValueError(f'Input path required{label} (pass positionally or via --input <path>).')
    return val


_COMMAND_EXAMPLES: dict[str, list[str]] = {
    'guide': ['optics.cmd guide --format markdown', 'optics.cmd guide zemax --format markdown'],
    'schema': ['optics.cmd schema', 'optics.cmd schema add-element', 'optics.cmd schema zmx-to-ope'],
    'capabilities': ['optics.cmd capabilities --summary'],
    'examples': ['optics.cmd examples --format model', 'optics.cmd examples keplerian_expander --format model --out model.ope.json --force'],
    'validate': ['optics.cmd validate model.ope.json --out normalized.ope.json --force'],
    'patch': ['optics.cmd patch model.ope.json --set /elements/@L1/parameters/thickness_mm=3.5 --out m2.ope.json --force'],
    'source': ['optics.cmd source model.ope.json --config source-options.json --model-out beam.ope.json', 'optics.cmd source beam.ope.json --csv angles.csv --model-out measured.ope.json'],
    'add-element': [
        'optics.cmd add-element model.ope.json --type lens --id L1 --focal-mm 60 --material N-BK7 --coating ideal_ar --after M1 --spacing-mm 40 --out m2.ope.json --force',
        'optics.cmd add-element m2.ope.json --type detector --id MON --inline --direction-filter backward --after L1 --spacing-mm 20 --out m3.ope.json --force',
    ],
    'auto-focus': ['optics.cmd auto-focus model.ope.json --detector CCD --out focused.ope.json --force'],
    'audit': ['optics.cmd audit model.ope.json --format markdown', 'optics.cmd audit system.zmx --config 1 --format markdown'],
    'inspect': ['optics.cmd inspect model.ope.json --coherence auto --out-dir output/run1 --force'],
    'trace': ['optics.cmd trace model.ope.json --coherence field_trace --detail hits --plot --out-dir output/trace1 --force'],
    'postprocess': ['optics.cmd postprocess output/trace1/result.json --format markdown'],
    'convergence': ['optics.cmd convergence cavity.ope.json --events 6,10,16 --format markdown'],
    'interferometry': [
        'optics.cmd interferometry cavity.zmx --mode sequential_superposition --configs 1,2,3 --out-plot fringes.png --force',
        'optics.cmd interferometry fields.npz --mode remix_routes --include-routes 0,1,2 --out-plot primary3.png --force',
    ],
    'render': ['optics.cmd render output/trace1/result.json --out dashboard.png --force'],
    'geometry': ['optics.cmd geometry model.ope.json --compact'],
    'performance': ['optics.cmd performance model.ope.json --options-file perf_opts.json --out perf.json --force'],
    'wave': ['optics.cmd wave model.ope.json --options-file wave_opts.json --out-dir output/wave1 --force'],
    'scan': ['optics.cmd scan model.ope.json --options-file scan_opts.json --out-dir output/scan1 --force'],
    'export': ['optics.cmd export output/trace1/result.json --kind interference_npz --out fields.npz --force'],
    'analyze': ['optics.cmd analyze model.ope.json --out analysis.json --force'],
    'compensate': [
        'optics.cmd compensate model.ope.json --grid 9 --out comp.json --force',
        'optics.cmd compensate model.ope.json --method bidirectional --field-index 0 --out bt.json --force',
        'optics.cmd compensate model.ope.json --options-file flex_opts.json --out comp.json --force',
    ],
    'exchange inspect-zmx': ['optics.cmd exchange inspect-zmx system.zmx'],
    'exchange split-configs': ['optics.cmd exchange split-configs multi.zmx --out-dir output/split_zmx --force'],
    'exchange strip-ignored': ['optics.cmd exchange strip-ignored single.zmx --out output/clean.zmx --force'],
    'exchange validate': ['optics.cmd exchange validate prescription.exchange.json'],
    'exchange from-ope': ['optics.cmd exchange from-ope model.ope.json --out prescription.exchange.json --force'],
    'exchange to-ope': ['optics.cmd exchange to-ope prescription.exchange.json --format model --launch-z-mm -10 --beam-diameter-mm 10 --out model.ope.json --force'],
    'exchange import-zemax': ['optics.cmd exchange import-zemax system.zmx --engine text --out prescription.exchange.json --force'],
    'exchange export-zemax': ['optics.cmd exchange export-zemax prescription.exchange.json --engine text --strict --out rebuilt.zmx --force'],
    'exchange zmx-to-ope': ['optics.cmd exchange zmx-to-ope system.zmx --config 1 --engine text --out cfg1.ope.json --force'],
    'exchange zmx-to-nonseq': ['optics.cmd exchange zmx-to-nonseq cavity.zmx --detector-placement cavity_inline --ar-upstream --out cav_ns.ope.json --force'],
    'exchange ope-to-zmx': ['optics.cmd exchange ope-to-zmx cfg1.ope.json --engine text --strict --out rebuilt.zmx --force'],
    'exchange ope-to-zmx-nsc': ['optics.cmd exchange ope-to-zmx-nsc cavity_nonseq.ope.json --spec-only --out cavity_nsc_spec.json --force'],
    'exchange compare': ['optics.cmd exchange compare system.zmx --wave 1 --grid 9 --out cmp.json --force'],
}


def _action_type_name(act: argparse.Action) -> str:
    if isinstance(act, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
        return 'boolean'
    if isinstance(act, argparse._AppendAction):
        return 'list[string]'
    if act.type is int:
        return 'integer'
    if act.type is float:
        return 'number'
    if act.type is not None:
        return getattr(act.type, '__name__', 'string')
    return 'string'


def extract_parser_schema(
    parser: argparse.ArgumentParser,
    *,
    command_key: str,
    examples: list[str] | None = None,
) -> dict[str, Any]:
    """Introspect a single argparse subparser into compact machine-readable JSON."""
    positionals: list[dict[str, Any]] = []
    options: list[dict[str, Any]] = []
    for act in parser._actions:
        if act.help is argparse.SUPPRESS:
            continue
        if isinstance(act, (argparse._HelpAction, argparse._VersionAction, argparse._SubParsersAction)):
            continue
        if not act.option_strings:
            entry: dict[str, Any] = dict(
                name=act.dest,
                required=act.nargs not in ('?', '*', argparse.REMAINDER),
                type=_action_type_name(act),
            )
            if act.choices is not None:
                entry['choices'] = list(act.choices)
            if act.help:
                entry['help'] = act.help
            positionals.append(entry)
        else:
            entry = dict(
                flags=list(act.option_strings),
                required=bool(getattr(act, 'required', False)),
                type=_action_type_name(act),
            )
            if act.choices is not None:
                entry['choices'] = list(act.choices)
            if act.default is not None and act.default is not argparse.SUPPRESS and act.default != [] and act.default is not False:
                entry['default'] = str(act.default) if not isinstance(act.default, (int, float, bool, str, list, dict)) else act.default
            if act.help:
                entry['help'] = act.help
            options.append(entry)

    out: dict[str, Any] = dict(
        schema='ope-cli-command-schema-v1',
        command=command_key,
        prog=parser.prog,
        description=(parser.description or '').strip(),
        positionals=positionals,
        options=options,
    )
    ex_list = examples if examples is not None else _COMMAND_EXAMPLES.get(command_key, [])
    if ex_list:
        out['examples'] = ex_list
    return out


def build_command_schema(command: str | None = None, subcommand: str | None = None) -> dict[str, Any]:
    """Return compact CLI index or live introspected schema for one specific command."""
    from .api_cli import build_parser as build_api_parser
    from .exchange_cli import build_parser as build_exchange_parser

    api_p, api_subs = build_api_parser()
    ex_p, ex_subs = build_exchange_parser()

    if not command:
        return dict(
            schema='ope-cli-schema-index-v1',
            usage='Run `optics.cmd schema <command>` or `optics.cmd schema exchange <subcommand>` for compact JSON flags.',
            tip='All file-taking commands accept input either positionally OR via `--input <path>`. Pass `--out` / `--out-dir` or `--compact` to keep stdout small.',
            commands={name: (sp.description or '').strip() for name, sp in api_subs.items()},
            exchange_commands={name: (sp.description or '').strip() for name, sp in ex_subs.items()},
        )

    cmd = command.strip()
    if cmd == 'exchange':
        if not subcommand:
            return dict(
                schema='ope-cli-schema-index-v1',
                command='exchange',
                usage='Run `optics.cmd schema exchange <subcommand>` (or `optics.cmd schema <subcommand>`) for exact flags.',
                exchange_commands={name: (sp.description or '').strip() for name, sp in ex_subs.items()},
            )
        sub = subcommand.strip()
        if sub in ex_subs:
            return extract_parser_schema(ex_subs[sub], command_key=f'exchange {sub}')
        matches = difflib.get_close_matches(sub, list(ex_subs.keys()), n=3, cutoff=0.4)
        raise CliUsageError(
            f"Unknown exchange subcommand '{sub}'",
            command='ope-optics schema exchange',
            suggested_flags=matches,
            valid_flags=list(ex_subs.keys()),
            help_command='optics.cmd exchange --help',
            schema_command='optics.cmd schema exchange',
        )

    if cmd in api_subs:
        return extract_parser_schema(api_subs[cmd], command_key=cmd)
    if cmd in ex_subs:
        # Shorthand: `optics.cmd schema zmx-to-ope` -> exchange zmx-to-ope
        return extract_parser_schema(ex_subs[cmd], command_key=f'exchange {cmd}')

    all_names = list(api_subs.keys()) + ['exchange'] + list(ex_subs.keys())
    matches = difflib.get_close_matches(cmd, all_names, n=3, cutoff=0.4)
    raise CliUsageError(
        f"Unknown command '{cmd}'",
        command='ope-optics schema',
        suggested_flags=matches,
        valid_flags=list(api_subs.keys()) + ['exchange'],
        help_command='optics.cmd --help',
        schema_command='optics.cmd schema',
    )


def compact_stdout_summary(operation: str, result: Any) -> dict[str, Any]:
    """Build a guaranteed-compact summary dict suitable for small-LLM stdout budgets."""
    if not isinstance(result, dict):
        return dict(operation=operation, summary=result)
    if operation == 'capabilities':
        from .api import capabilities
        return capabilities(summary=True)
    if operation == 'inspect':
        out = {
            k: result[k]
            for k in ('schema', 'model_id', 'mode', 'coherence_mode_used', 'quality', 'checks', 'verification_tiers', 'zero_hit_diagnostics', 'files')
            if k in result
        }
        out['compact'] = True
        return out
    if operation == 'trace':
        dets = [
            {k: d[k] for k in ('id', 'count', 'weight', 'geometric_received_power_w', 'centroid_mm', 'rms_radius_mm') if k in d}
            for d in result.get('detectors', [])
        ]
        intf = [
            {k: r[k] for k in ('detector_id', 'wavelength_nm', 'coherent_total_power', 'interference_received_power_w', 'incoherent_total_power', 'fringe_visibility', 'truncation_audit') if k in r}
            for r in result.get('interference', [])
        ]
        out = dict(
            schema=result.get('schema'),
            compact=True,
            counts=result.get('counts'),
            budget=result.get('budget'),
            detectors=dets,
            warnings=result.get('warnings', []),
        )
        if 'source_diagnostics' in result:
            out['source_diagnostics'] = result['source_diagnostics']
        if intf:
            out['interference_summary'] = intf
        return out
    if operation == 'geometry':
        surfs = (result.get('frame') or {}).get('model', {}).get('surfaces', [])
        if not surfs:
            surfs = result.get('surfaces', [])
        return dict(
            schema=result.get('schema'),
            compact=True,
            surface_count=len(surfs),
            surfaces=[
                {k: s[k] for k in ('id', 'type', 'element_id', 'position_mm', 'rotation_deg', 'radius_mm', 'aperture') if k in s}
                for s in surfs
            ],
        )
    if operation == 'performance':
        analyses = []
        for a in result.get('analyses', []):
            analyses.append(dict(
                field_id=a.get('field_id'),
                wavelength_nm=a.get('wavelength_nm'),
                spot_rms_mm=(a.get('spot') or {}).get('rms_radius_mm'),
                wavefront_rms_nm=(a.get('wavefront') or {}).get('rms_nm'),
                wavefront_pv_nm=(a.get('wavefront') or {}).get('pv_nm'),
                image_na=a.get('image_na'),
            ))
        return dict(schema=result.get('schema'), compact=True, analyses=analyses, warnings=result.get('warnings', []))
    if operation == 'validate':
        m = result.get('model') or result.get('scene') or result
        elems = m.get('elements') or m.get('components') or []
        return dict(
            schema=m.get('schema'),
            compact=True,
            id=m.get('id'),
            mode=m.get('mode'),
            element_count=len(elems),
            element_ids=[e.get('id') for e in elems if isinstance(e, dict) and e.get('id')],
            media_ids=list((m.get('media') or {}).keys()),
        )
    # Generic fallback (wave / scan / analyze / compensate)
    out = dict(schema=result.get('schema'), compact=True, keys=list(result.keys()))
    for k in ('execution_status', 'convergence', 'warnings', 'summary', 'metrics', 'method', 'detector_id'):
        if k in result:
            out[k] = result[k]
    return out
