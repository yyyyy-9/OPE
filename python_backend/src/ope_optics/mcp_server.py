"""Standard STDIO Model Context Protocol (MCP) Server for Optical Path Explorer.

Zero external MCP SDK dependency: speaks MCP JSON-RPC 2.0 over stdin/stdout
(auto-detecting both MCP newline-delimited JSON-RPC and Content-Length framing).

Safety & Ergonomics:
- Enforces workspace directory boundaries (`--workdir` / `OPE_MCP_WORKDIR`; defaults to CWD when launched as CLI).
- Non-destructive by default (`force=false`): mutating tools create new sibling files when `out_path` is omitted
  instead of silently overwriting source models.
- Returns compact structured JSON summaries (`quality`, `checks`, `key_metrics`, `artifacts` file paths)
  plus MCP `structuredContent` so AI agents read full reports/JSONs on demand without bloating context.

Launch via:
  optics-mcp.cmd [--workdir <dir>]
or:
  python -m ope_optics.mcp_server [--workdir <dir>]
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import difflib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

from . import __version__
from .execution import SCHEMA as EXECUTION_SCHEMA

COMPENSATION_OPTIONS = EXECUTION_SCHEMA["$defs"]["compensateOptions"]["properties"]


SERVER_INFO = {
    'name': 'ope-optics-mcp',
    'version': __version__,
}


class WorkspaceBoundaryError(PermissionError):
    """Raised when an MCP tool attempts to read or write outside allowed workspace roots."""

    def __init__(self, message: str, *, allowed_roots: list[str], access: str):
        super().__init__(message)
        self.allowed_roots = allowed_roots
        self.access = access


@dataclass(frozen=True)
class WorkspacePolicy:
    """Path-confinement policy for MCP file operations."""

    write_roots: tuple[Path, ...] = ()
    read_roots: tuple[Path, ...] = ()
    enforced: bool = False

    @classmethod
    def from_config(
        cls,
        workspace_roots: list[str | Path] | tuple[str | Path, ...] | None = None,
        *,
        default_cwd_if_unset: bool = False,
        extra_read_roots: list[str | Path] | None = None,
    ) -> 'WorkspacePolicy':
        if workspace_roots is not None:
            w_roots = tuple(Path(r).expanduser().resolve() for r in workspace_roots if str(r).strip())
            enforced = bool(w_roots)
        else:
            env_wd = os.environ.get('OPE_MCP_WORKDIR', '').strip()
            if env_wd:
                w_roots = tuple(Path(p).expanduser().resolve() for p in env_wd.split(os.pathsep) if p.strip())
                enforced = bool(w_roots)
            elif default_cwd_if_unset and os.environ.get('OPE_MCP_ALLOW_ANY_PATH', '').strip() != '1':
                w_roots = (Path.cwd().resolve(),)
                enforced = True
            else:
                w_roots = ()
                enforced = False

        r_list = list(w_roots)
        for er in (extra_read_roots or ()):
            if str(er).strip():
                rp = Path(er).expanduser().resolve()
                if rp not in r_list:
                    r_list.append(rp)
        app_root = os.environ.get('OPE_APP_ROOT', '').strip()
        if enforced and app_root:
            ap = Path(app_root).expanduser().resolve()
            if ap not in r_list:
                r_list.append(ap)
        return cls(write_roots=w_roots, read_roots=tuple(r_list), enforced=enforced)

    def _resolve(self, raw_path: str | Path) -> Path:
        p = Path(raw_path).expanduser()
        if not p.is_absolute() and self.write_roots:
            p = self.write_roots[0] / p
        return p.resolve()

    def _is_within(self, resolved: Path, roots: tuple[Path, ...]) -> bool:
        for root in roots:
            if resolved.is_relative_to(root):
                return True
            if os.name == 'nt':
                # Existing Windows directories can have both long and 8.3 names.
                # Compare ancestor identities, including for not-yet-created outputs.
                for ancestor in (resolved, *resolved.parents):
                    try:
                        if ancestor.samefile(root):
                            return True
                    except OSError:
                        continue
        return False

    def resolve_read(self, raw_path: str | Path) -> Path:
        p = Path(raw_path).expanduser()
        if not p.is_absolute() and self.read_roots:
            # Prefer workspace write_root, then fall back to read-only roots (e.g. OPE_APP_ROOT examples) if file exists there
            for root in self.read_roots:
                cand = (root / p).resolve()
                if self._is_within(cand, self.read_roots) and cand.exists():
                    return cand
        resolved = self._resolve(raw_path)
        if self.enforced and not self._is_within(resolved, self.read_roots):
            roots_str = [str(r) for r in self.read_roots]
            raise WorkspaceBoundaryError(
                f'Read path is outside allowed MCP workspace roots: {resolved}',
                allowed_roots=roots_str,
                access='read',
            )
        return resolved

    def resolve_write(self, raw_path: str | Path) -> Path:
        resolved = self._resolve(raw_path)
        if self.enforced and not self._is_within(resolved, self.write_roots):
            roots_str = [str(r) for r in self.write_roots]
            raise WorkspaceBoundaryError(
                f'Write path is outside allowed MCP workspace roots: {resolved}',
                allowed_roots=roots_str,
                access='write',
            )
        return resolved

    def derive_new_path(self, source_path: Path, suffix: str) -> Path:
        """Create a non-destructive derived sibling path (or inside write_roots[0] if source is read-only)."""
        name = source_path.name
        if name.lower().endswith('.ope.json'):
            stem, ext = name[:-9], '.ope.json'
        else:
            stem, ext = source_path.stem, source_path.suffix or '.json'

        parent = source_path.parent
        if self.enforced and self.write_roots and not self._is_within(parent.resolve(), self.write_roots):
            parent = self.write_roots[0]

        safe_suffix = ''.join(ch if (ch.isalnum() or ch in ('_', '-')) else '_' for ch in suffix).strip('_') or 'edited'
        candidate = parent / f'{stem}_{safe_suffix}{ext}'
        counter = 2
        while candidate.exists():
            candidate = parent / f'{stem}_{safe_suffix}_{counter}{ext}'
            counter += 1
        return self.resolve_write(candidate)

    def to_dict(self) -> dict[str, Any]:
        return dict(
            enforced=self.enforced,
            write_roots=[str(r) for r in self.write_roots],
            read_roots=[str(r) for r in self.read_roots],
        )


TOOLS = [
    {
        'name': 'ope_capabilities',
        'description': 'Get OPE capabilities summary: supported optical element types, media models, system templates, units, workspace safety policy, and workflows.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'detail': {'type': 'string', 'enum': ['summary', 'full'], 'default': 'summary'},
            },
        },
    },
    {
        'name': 'ope_create_from_template',
        'description': 'Create a normalized ope-optical-model-v1 JSON file from a built-in optical system archetype (e.g. singlet, splitter, folded_mirror, grating_littrow, keplerian_expander, focusing_tilted_sensor, fresnel_aperture_bench, birefringent_displacer, cylindrical_shaper). Refuses to overwrite existing files unless force=true.',
        'inputSchema': {
            'type': 'object',
            'required': ['template_id', 'out_path'],
            'properties': {
                'template_id': {'type': 'string'},
                'out_path': {'type': 'string', 'description': 'Output .ope.json file path inside workspace'},
                'force': {'type': 'boolean', 'default': False, 'description': 'Set true to explicitly overwrite an existing file'},
            },
        },
    },
    {
        'name': 'ope_convert_zmx',
        'description': 'Deterministic read-only inspection (inspect_zmx), multi-config splitting into standalone single-config .zmx files with ignored-surface removal (split_configs / strip_ignored), and bidirectional conversion between Zemax .zmx (+ .AGF glass catalogs, COAT, DGRATING, FZERNIKE/SZERNIKE, cylindrical TOROIDAL, MCE) and OPE .ope.json models OR intermediate ope-lens-exchange-v1 JSON files (for ope_to_zmx, plus physical non-sequential merge via zmx_to_nonseq with cavity_inline lossless return monitor and ar_upstream coating). NEVER hand-parse .zmx coordinates in LLM text — always call this tool. Refuses to overwrite existing files unless force=true.',
        'inputSchema': {
            'type': 'object',
            'required': ['direction'],
            'properties': {
                'direction': {'type': 'string', 'enum': ['inspect_zmx', 'split_configs', 'strip_ignored', 'zmx_to_ope', 'zmx_to_nonseq', 'ope_to_zmx', 'ope_to_zmx_nsc']},
                'input_path': {'type': 'string', 'description': 'Path to .zmx, .ope.json, or ope-lens-exchange-v1 JSON file'},
                'input_paths': {'type': 'array', 'items': {'type': 'string'}, 'description': 'For zmx_to_nonseq: optional list of already-split single-config .zmx paths instead of one multi-config .zmx'},
                'out_path': {'type': 'string', 'description': 'Output file path (required for strip_ignored, zmx_to_ope, zmx_to_nonseq, ope_to_zmx, ope_to_zmx_nsc; optional JSON output for inspect_zmx)'},
                'out_dir': {'type': 'string', 'description': 'Output directory for split_configs (writes independent single-config *_cfgN.zmx files + split manifest)'},
                'config': {'type': 'integer', 'description': '1-based Zemax multi-configuration index for zmx_to_ope or strip_ignored'},
                'configs': {'type': 'array', 'items': {'type': 'integer'}, 'description': '1-based Zemax config indices for split_configs or zmx_to_nonseq (defaults to all)'},
                'strip_ignored': {'type': 'boolean', 'default': True, 'description': 'For split_configs: strip ignored surfaces (HIDE/IGNR) from each exported single-config .zmx'},
                'keep_raw': {'type': 'boolean', 'default': False, 'description': 'For split_configs: retain BOTH Stage-1 raw single-config (*_cfgN_raw.zmx) and Stage-2 stripped (*_cfgN.zmx) files'},
                'detector_placement': {'type': 'string', 'enum': ['behind_source', 'cavity_tap', 'cavity_inline'], 'default': 'behind_source', 'description': 'cavity_inline places a lossless non-absorbing direction_filter=backward monitor right in front of the cavity'},
                'detector_offset_mm': {'type': 'number', 'default': 10.0},
                'detector_pixels': {'type': 'integer', 'default': 64},
                'max_events': {'type': 'integer', 'default': 16},
                'exclude_surface_ids': {'type': 'array', 'items': {'type': 'string'}},
                'surface_reflectances': {'type': 'object'},
                'ar_upstream': {'type': 'boolean', 'default': False, 'description': 'For zmx_to_nonseq: apply ideal_ar coating to refractive collimator/lens surfaces upstream of the cavity'},
                'surface_coatings': {'type': 'object', 'description': 'For zmx_to_nonseq: per-surface coating overrides mapping surface ID to OPE coating dict (ideal_ar/scalar/multilayer/smm) or standard Zemax COAT token (AR, I.50, I.95, I.99, ideal_ar)'},
                'strict': {'type': 'boolean', 'default': False, 'description': 'For ope_to_zmx: refuse to publish surfaces with lossy, conflicting, or unregistered COATING.DAT coating physics'},
                'apply_zmx_coatings': {'type': 'boolean', 'default': True, 'description': 'For OPE imports: auto-map standard OpticStudio COATING.DAT tokens (AR, I.0, I.05, I.50, I.95, I.98, I.99, I.995, I.99999999) onto OPE surfaces; unregistered tokens are flagged as lossy instead of fabricated'},
                'include_conflicting_mirrors': {'type': 'boolean', 'default': False},
                'allow_extended': {'type': 'boolean', 'description': 'For ope_to_zmx: export DGRATING / FZERNIKE / SZERNIKE / cylindrical TOROIDAL surfaces (defaults true for text/auto)'},
                'engine': {'type': 'string', 'enum': ['auto', 'text', 'native'], 'default': 'auto'},
                'stop_id': {'type': 'string', 'description': 'Optional interior STOP surface ID for ope_to_zmx'},
                'spec_only': {'type': 'boolean', 'default': False, 'description': 'For ope_to_zmx_nsc: write portable ope-zmx-nsc-spec-v1 JSON without invoking OpticStudio'},
                'trace_nsc': {'type': 'boolean', 'default': False, 'description': 'For ope_to_zmx_nsc: run native INSCRayTrace after building the NSC .zmx'},
                'zrd_summary': {'type': 'boolean', 'default': False, 'description': 'For ope_to_zmx_nsc: save and summarize top returning .ZRD ray routes (implies trace_nsc)'},
                'analysis_rays': {'type': 'integer', 'default': 100000, 'description': 'For ope_to_zmx_nsc: NSC source NumberOfAnalysisRays'},
                'source_half_width_mm': {'type': 'number', 'description': 'For ope_to_zmx_nsc: override NSC source half-width (mm)'},
                'detector_half_width_mm': {'type': 'number', 'description': 'For ope_to_zmx_nsc: override DetectorRectangle half-width (mm)'},
                'agf_dir': {'type': 'string'},
                'force': {'type': 'boolean', 'default': False},
            },
        },
    },
    {
        'name': 'ope_audit_geometry',
        'description': 'Fast (<20 ms) deterministic 3D optical geometry & topological sequence sanity verifier for any .ope.json or .zmx file. Detects off-vertex/off-aperture chief-ray hits (even on unbounded mirrors/plates), unexpected backward ray steps (t < 0), out-of-order surfaces, clipping, and missed detectors without relying on LLM judgment.',
        'inputSchema': {
            'type': 'object',
            'required': ['input_path'],
            'properties': {
                'input_path': {'type': 'string', 'description': 'Path to .ope.json, scene JSON, or .zmx file'},
                'config': {'type': 'integer', 'description': '1-based Zemax multi-configuration index when input_path is .zmx'},
                'engine': {'type': 'string', 'enum': ['auto', 'text', 'native'], 'default': 'auto', 'description': 'Zemax reader engine when input_path is .zmx'},
                'agf_dir': {'type': 'string', 'description': 'Optional .AGF glass catalog directory when input_path is .zmx'},
                'detail': {'type': 'string', 'enum': ['compact', 'full'], 'default': 'compact'},
            },
        },
    },
    {
        'name': 'ope_patch_model',
        'description': 'Safely modify an OPE optical model JSON using @ID JSON Pointers via updates (replace existing keys), removals (delete keys), or explicit operations (add/replace/remove), then validate/normalize it. Non-destructive by default: creates a new *_patched.ope.json file when out_path is omitted.',
        'inputSchema': {
            'type': 'object',
            'required': ['input_path'],
            'properties': {
                'input_path': {'type': 'string'},
                'out_path': {'type': 'string', 'description': 'Optional output path; creates a new *_patched file if omitted'},
                'updates': {
                    'type': 'object',
                    'description': 'Mapping of existing JSON Pointer paths (supporting /elements/@ID/...) to replacement values',
                },
                'removals': {
                    'type': 'array',
                    'items': {'type': 'string'},
                    'description': 'List of JSON Pointer paths to remove (e.g. ["/elements/@L1_front/parameters/interaction/coating"])',
                },
                'operations': {
                    'type': 'array',
                    'items': {'type': 'object'},
                    'description': 'Explicit RFC-6902-style operations: [{"op": "add"|"replace"|"remove", "path": "/...", "value": ...}] (use op="add" to insert a new optional field such as a coating)',
                },
                'force': {'type': 'boolean', 'default': False, 'description': 'Allow overwriting an existing out_path'},
            },
        },
    },
    {
        'name': 'ope_source',
        'description': 'Inspect source moments or configure illumination on a model copy. Supply out_path when editing. CSV embeds weighted angular or joint position-angle rows. See docs/EXTENDED_SOURCES.md.',
        'inputSchema': {'type':'object', 'required':['input_path'], 'properties':{
            'input_path':{'type':'string'}, 'out_path':{'type':'string'},
            'samples_out':{'type':'string','description':'Optional normalized CSV output path'},
            'settings':{'type':'object','description':'Illumination overrides, e.g. {"divergence_x_mrad":1,"extended":{"angular":"gaussian","width":"fwhm","angle_samples":[17,1]}}'},
            'csv_path':{'type':'string','description':'ax_mrad,ay_mrad,weight optionally preceded by x_mm,y_mm'},
            'force':{'type':'boolean','default':False}}},
    },
    {
        'name': 'ope_inspect_system',
        'description': 'One-shot system-level simulation, deterministic 3D geometry/sequence sanity audit, & visual inspection! Accepts a .ope.json OR .zmx file (converting .zmx deterministically in code — never hand-parse .zmx), runs physical ray/field tracing, sequential performance (when compatible), optional coherent convergence audit, writes report.md + JSONs + PNG plots into out_dir, and returns a compact structured summary (verification_tiers, quality, checks, key_metrics, and artifact paths).',
        'inputSchema': {
            'type': 'object',
            'required': ['input_path', 'out_dir'],
            'properties': {
                'input_path': {'type': 'string', 'description': 'Path to .ope.json, scene JSON, or .zmx file'},
                'out_dir': {'type': 'string', 'description': 'Directory to write report.md, JSONs, and PNG plots'},
                'coherence': {'type': 'string', 'enum': ['auto', 'field_trace', 'coherent', 'independent'], 'default': 'auto'},
                'run_performance': {'type': 'boolean', 'default': True},
                'render_plots': {'type': 'boolean', 'default': True},
                'check_convergence': {'type': 'boolean', 'default': False},
                'config': {'type': 'integer', 'description': '1-based Zemax multi-configuration index (omit to use the active configuration saved in .zmx)'},
                'engine': {'type': 'string', 'enum': ['auto', 'text', 'native'], 'default': 'auto', 'description': 'Zemax reader engine when input_path is .zmx'},
                'agf_dir': {'type': 'string', 'description': 'Optional .AGF glass catalog directory when input_path is .zmx'},
                'apply_zmx_coatings': {'type': 'boolean', 'default': True, 'description': 'For .zmx inputs: map standard OpticStudio COATING.DAT tokens onto OPE surfaces (false keeps coatings inactive and preserves loss diagnostics)'},
                'detail': {'type': 'string', 'enum': ['compact', 'full'], 'default': 'compact', 'description': 'compact returns quality score, key metrics & artifact paths; full also embeds markdown_report'},
                'force': {'type': 'boolean', 'default': False, 'description': 'Allow writing into an existing non-empty out_dir'},
            },
        },
    },
    {
        'name': 'ope_add_element',
        'description': 'Semantically add a lens (by focal_mm or radii, with per-face coatings/TMM and wedge), mirror (flat/curved), plate, birefringent_plate, splitter (with coating/SMM), stop, curved/coherent diffraction grating, cylindrical_lens, or detector (inline=true + direction_filter=forward/backward for lossless directional monitors) downstream of an existing element or SOURCE. Automatically traces the upstream chief ray to compute exact 3D position and Euler rotation without manual angle math! Non-destructive by default: creates a new sibling file when out_path is omitted.',
        'inputSchema': {
            'type': 'object',
            'required': ['input_path', 'elem_type'],
            'properties': {
                'input_path': {'type': 'string'},
                'out_path': {'type': 'string', 'description': 'Optional output path; creates a new *_add_<ID> file if omitted'},
                'elem_type': {'type': 'string', 'enum': ['lens', 'cylindrical_lens', 'mirror', 'plate', 'birefringent_plate', 'splitter', 'stop', 'grating', 'jones', 'detector']},
                'elem_id': {'type': 'string'},
                'name': {'type': 'string'},
                'after': {'type': 'string', 'description': 'Upstream element ID or SOURCE'},
                'spacing_mm': {'type': 'number', 'default': 20.0},
                'branch': {'type': 'string', 'enum': ['primary', 'R', 'T'], 'default': 'primary'},
                'tilt_deg': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 3, 'maxItems': 3, 'default': [0.0, 0.0, 0.0]},
                'diameter_mm': {'type': 'number', 'default': 25.0},
                'width_mm': {'type': 'number'},
                'height_mm': {'type': 'number'},
                'thickness_mm': {'type': 'number'},
                'focal_mm': {'type': 'number'},
                'radius1_mm': {'type': 'number'},
                'radius2_mm': {'type': 'number'},
                'radius_mm': {'type': 'number', 'description': 'Curvature radius (mm) for curved grating or mirror'},
                'conic': {'type': 'number', 'default': 0.0, 'description': 'Conic constant for curved grating or mirror'},
                'profile': {'type': 'string', 'enum': ['sphere', 'conic', 'cylinder_u', 'cylinder_v'], 'description': 'Surface profile for lens, mirror, or curved grating'},
                'material': {'type': 'string', 'description': 'N-BK7, fused_silica, CaF2, SF11, calcite, quartz, or existing media key'},
                'index': {'type': 'number'},
                'inline': {'type': 'boolean', 'default': False},
                'direction_filter': {'type': 'string', 'enum': ['both', 'forward', 'backward'], 'default': 'both', 'description': 'For detector: record rays traveling along +n (forward), -n (backward), or both'},
                'coating': {'description': 'Coating spec dict ({type: ideal_ar|scalar|multilayer|smm, ...}) or standard Zemax COAT string (ideal_ar, AR, I.95, I.50)'},
                'coating_front': {'description': 'Front-face coating spec dict or Zemax COAT string for lens/plate'},
                'coating_back': {'description': 'Back-face coating spec dict or Zemax COAT string for lens/plate'},
                'wedge_x_deg': {'type': 'number', 'default': 0.0},
                'wedge_y_deg': {'type': 'number', 'default': 0.0},
                'reflectance': {'type': 'number'},
                'transmittance': {'type': 'number'},
                'opening_mm': {'type': 'number'},
                'grooves_mm': {'type': 'number', 'default': 600.0},
                'order': {'type': 'integer', 'default': 1},
                'groove_angle_deg': {'type': 'number', 'default': 0.0},
                'grating_mode': {'type': 'string', 'enum': ['reflection', 'transmission'], 'default': 'reflection'},
                'coherent_grating': {'type': 'boolean', 'default': False, 'description': 'Enable exact Fermat chord coherent phase and polarized TE/TM efficiencies on grating'},
                'te_efficiency': {'type': 'number'},
                'tm_efficiency': {'type': 'number'},
                'te_phase_rad': {'type': 'number', 'default': 0.0},
                'tm_phase_rad': {'type': 'number', 'default': 0.0},
                'orders': {'type': 'array', 'description': 'Optional multi-order grating diffraction table (supports per-order efficiency, phase, 2x2 jones, or RCWA scattering_table)'},
                'vls_coeffs': {'type': 'array', 'items': {'type': 'number'}, 'description': '1D Variable Line Spacing (VLS) grating coefficients [h1, h2, ...] in lines/mm^(k+1)'},
                'phase_poly': {'description': '2D generalized grating phase polynomial Phi(u, v) terms [[p, q, coeff], ...] or {units, terms}'},
                'phase_origin_rad': {'type': 'number', 'description': 'Constant groove registration phase origin (rad)'},
                'scattering_table': {'type': 'object', 'description': 'External k_parallel / angle_deg tabulated RCWA/LIVIA complex 2x2 Jones scattering table'},
                'zones': {'type': 'array', 'description': 'Planar spatial zone partitions (rectangle/circle/annulus/all) for grating or jones surface'},
                'jones_kind': {'type': 'string', 'enum': ['bypass', 'absorb', 'polarizer', 'waveplate', 'rotator', 'custom'], 'default': 'bypass'},
                'axis_deg': {'type': 'number', 'default': 0.0},
                'fast_axis_deg': {'type': 'number', 'default': 0.0},
                'retardance_waves': {'type': 'number', 'default': 0.0},
                'retardance_rad': {'type': 'number'},
                'waveplate_type': {'type': 'string', 'enum': ['qwp', 'hwp']},
                'angle_deg': {'type': 'number', 'default': 0.0},
                'phase_rad': {'type': 'number', 'default': 0.0},
                'jones_matrix': {'type': 'array', 'description': 'Passive 2x2 complex matrix of [re, im] pairs when jones_kind="custom"'},
                'reciprocal': {'type': 'boolean', 'description': 'For rotator: false=Faraday (non-reciprocal), true=optical activity (reciprocal)'},
                'pixels_x': {'type': 'integer', 'default': 81},
                'pixels_y': {'type': 'integer', 'default': 81},
                'force': {'type': 'boolean', 'default': False, 'description': 'Allow overwriting an existing out_path'},
            },
        },
    },
    {
        'name': 'ope_auto_focus',
        'description': 'Automatically place a detector at the exact 3D best focal point (or centered on a collimated beam) and align its normal perpendicular to the upstream chief ray (+ optional defocus_mm and relative tilt_deg). Non-destructive by default: creates a new *_focused file when out_path is omitted.',
        'inputSchema': {
            'type': 'object',
            'required': ['input_path'],
            'properties': {
                'input_path': {'type': 'string'},
                'out_path': {'type': 'string', 'description': 'Optional output path; creates a new *_focused file if omitted'},
                'detector_id': {'type': 'string'},
                'defocus_mm': {'type': 'number', 'default': 0.0},
                'tilt_deg': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 3, 'maxItems': 3, 'default': [0.0, 0.0, 0.0]},
                'align_normal': {'type': 'boolean', 'default': True},
                'force': {'type': 'boolean', 'default': False, 'description': 'Allow overwriting an existing out_path'},
            },
        },
    },
    {
        'name': 'ope_check_coherent_convergence',
        'description': 'Audit coherent path-truncation convergence vs tracing.max_events on multi-reflection cavities/interferometers. Checks total coherent power, passive energy conservation (P_coh <= P_launched), fringe visibility, 2D intensity L2 drift, and complex field phase stability. Returns a compact structured summary by default.',
        'inputSchema': {
            'type': 'object',
            'required': ['input_path'],
            'properties': {
                'input_path': {'type': 'string'},
                'detector_id': {'type': 'string'},
                'coherence': {'type': 'string', 'enum': ['coherent', 'field_trace', 'auto'], 'default': 'coherent'},
                'event_steps': {'type': 'array', 'items': {'type': 'integer'}},
                'max_events_cap': {'type': 'integer', 'default': 24},
                'tol_power': {'type': 'number', 'default': 0.001},
                'tol_visibility': {'type': 'number', 'default': 0.002},
                'tol_intensity_l2': {'type': 'number', 'default': 0.005},
                'tol_phase_rad': {'type': 'number', 'default': 0.05},
                'out_path': {'type': 'string', 'description': 'Optional path (.json or .md) to save the full convergence report'},
                'detail': {'type': 'string', 'enum': ['compact', 'full'], 'default': 'compact'},
                'force': {'type': 'boolean', 'default': False},
            },
        },
    },
    {
        'name': 'ope_render_plots',
        'description': 'Headlessly render PNG/SVG plots (dashboard, 2D optical layout, detector irradiance/PSF/fringes, sequential performance, or scalar/ASR wave field) from any OPE model or result JSON.',
        'inputSchema': {
            'type': 'object',
            'required': ['input_path', 'out_target'],
            'properties': {
                'input_path': {'type': 'string'},
                'out_target': {'type': 'string', 'description': 'Output .png/.svg file path or output directory'},
                'detector_id': {'type': 'string'},
                'projection': {'type': 'string', 'enum': ['auto', 'XZ', 'YZ', 'XY'], 'default': 'auto'},
                'force': {'type': 'boolean', 'default': False},
            },
        },
    },
    {
        'name': 'ope_propagate_asr',
        'description': 'Run standalone arbitrary-plane Angular Spectrum Rearrangement (ASR) or High-NA Richards-Wolf Vectorial Debye-ASR diffraction onto tilted/orthogonal planes and optionally render the output field plot.',
        'inputSchema': {
            'type': 'object',
            'required': ['mode', 'wavelength_nm'],
            'properties': {
                'mode': {'type': 'string', 'enum': ['scalar_gaussian', 'vector_high_na_focus']},
                'wavelength_nm': {'type': 'number'},
                'index': {'type': 'number', 'default': 1.0},
                'waist_mm': {'type': 'number', 'default': 0.2},
                'z_mm': {'type': 'number', 'default': 20.0},
                'na': {'type': 'number', 'default': 0.9},
                'focal_mm': {'type': 'number', 'default': 2.0},
                'tilt_deg': {
                    'type': 'array',
                    'items': {'type': 'number'},
                    'minItems': 3,
                    'maxItems': 3,
                    'default': [0.0, 30.0, 0.0],
                },
                'grid_res': {'type': 'integer', 'default': 128},
                'out_plot_path': {'type': 'string', 'description': 'Optional PNG path to render intensity & phase'},
                'force': {'type': 'boolean', 'default': False},
            },
        },
    },
    {
        'name': 'ope_compensate_wavefront',
        'description': 'Run multi-field wavefront compensation (Zernike phase plate or freeform surface sag) via PyTorch-free direct-Newton (default), direct-Fermat, exact single-field bidirectional Fermat back-trace (bidirectional), or PyTorch float64 L-BFGS (torch-lbfgs/scipy-lbfgs with optional warm_start). Always saves a retraceable compensated model when out_model_path is given.',
        'inputSchema': {
            'type': 'object',
            'required': ['input_path'],
            'properties': {
                'input_path': {'type': 'string'},
                'out_model_path': {'type': 'string', 'description': 'Optional output path for the retraceable compensated model JSON (works for both phase and zernike_sag)'},
                **{key:rule for key,rule in COMPENSATION_OPTIONS.items() if key!='basis'},
                'force': {'type': 'boolean', 'default': False},
            },
        },
    },
    {
        'name': 'ope_analyze_interferometry',
        'description': 'Pure post-processing & archive interferometry workbench (decoupled from ray tracing). Modes: sequential_superposition (coherently superimpose multi-config .zmx or sequential trace files on a shared physical u,v plane with Nyquist check), export_npz (export exact 3x3 Gauss-Legendre complex-field .npz archive), remix_routes (zero-retrace route filtering and coating amplitude/phase remix on .npz), and ftpsi_spectrum (FTPSI wavenumber-to-cavity-OPL peak resolution from .npz, JSON stack, or multi-config .zmx). Refuses to overwrite existing files unless force=true.',
        'inputSchema': {
            'type': 'object',
            'required': ['mode'],
            'properties': {
                'mode': {'type': 'string', 'enum': ['sequential_superposition', 'export_npz', 'remix_routes', 'route_overlap', 'route_evolution', 'ftpsi_spectrum']},
                'superposition_mode': {'type': 'string', 'enum': ['auto', 'field', 'opl'], 'default': 'auto', 'description': 'Superposition phase engine (auto prefers traced 3D complex vector field when available)'},
                'aperture_mode': {'type': 'string', 'enum': ['intersection', 'union'], 'default': 'intersection', 'description': 'Evaluate on common pupil intersection or full union receiver window'},
                'analyzer_angles_deg': {'type': 'array', 'items': {'type': 'number'}, 'description': 'Virtual linear analyzer angles (deg) for route_overlap or field superposition'},
                'jones_uv': {'type': 'array', 'description': 'Optional launch polarization [[re_u, im_u], [re_v, im_v]] when tracing models on the fly'},
                'wavelength_index': {'type': 'integer', 'default': 0},
                'field_index': {
                    'oneOf': [{'type': 'integer'}, {'type': 'string', 'enum': ['all']}],
                    'default': 0,
                    'description': '0-based field/angular-mode index, or "all" to aggregate across all independent modes in route_overlap',
                },
                'max_routes': {'type': 'integer', 'default': 16},
                'input_path': {'type': 'string', 'description': 'Path to .zmx, .ope.json, trace .json, or .npz archive'},
                'input_paths': {'type': 'array', 'items': {'type': 'string'}, 'description': 'List of >=2 sequential .ope.json / trace .json paths for sequential_superposition'},
                'configs': {'type': 'array', 'items': {'type': 'integer'}, 'description': '1-based Zemax config indices (defaults to all configs in .zmx)'},
                'amplitudes': {'type': 'array', 'items': {'type': 'number'}},
                'phase_offsets_rad': {'type': 'array', 'items': {'type': 'number'}},
                'detector_id': {'type': 'string'},
                'field_id': {'type': 'string'},
                'wavelength_nm': {'type': 'number'},
                'grid_size': {'type': 'integer', 'default': 128},
                'u_bounds_mm': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 2, 'maxItems': 2},
                'v_bounds_mm': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 2, 'maxItems': 2},
                'remove_mean_tilt': {'type': 'boolean', 'default': False},
                'samples_x': {'type': 'integer'},
                'coherence': {'type': 'string', 'enum': ['coherent', 'field_trace'], 'default': 'coherent'},
                'include_routes': {'type': 'array', 'description': 'Route indices or label substrings to keep in remix_routes'},
                'exclude_routes': {'type': 'array', 'description': 'Route indices or label substrings to drop in remix_routes'},
                'route_weights': {'type': 'object', 'description': 'Mapping of route index/label to amplitude weight multiplier'},
                'route_phases_rad': {'type': 'object', 'description': 'Mapping of route index/label to extra phase shift (rad)'},
                'wavelength_sweep_nm': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 3, 'maxItems': 3, 'description': '[start_nm, stop_nm, count] for ftpsi_spectrum on multi-config .zmx'},
                'zero_pad_factor': {'type': 'integer', 'default': 8},
                'top_peaks': {'type': 'integer', 'default': 5},
                'agf_dir': {'type': 'string'},
                'engine': {'type': 'string', 'enum': ['auto', 'text', 'native'], 'default': 'auto'},
                'out_path': {'type': 'string', 'description': 'Optional JSON/.npz output path (required for export_npz)'},
                'out_plot_path': {'type': 'string', 'description': 'Optional headless PNG plot path (fringe map or FTPSI spectrum)'},
                'force': {'type': 'boolean', 'default': False},
            },
        },
    },
]


def _round_opt(val: Any, digits: int = 6) -> float | None:
    if val is None:
        return None
    return round(float(val), digits)


def _compact_inspect_response(res: dict[str, Any]) -> dict[str, Any]:
    """Build a token-efficient structured summary of inspect_system() with quality score, checks, key metrics & file paths."""
    artifacts: dict[str, Any] = {}
    det_pngs: dict[str, str] = {}
    for f in res.get('files', []):
        kind = f.get('kind')
        path = f.get('path')
        name = f.get('name', '')
        if not path:
            continue
        if kind == 'markdown':
            artifacts['report_md'] = path
        elif kind == 'plot_dashboard':
            artifacts['dashboard_png'] = path
        elif kind == 'plot_layout':
            artifacts['layout_png'] = path
        elif kind == 'plot_performance':
            artifacts['performance_png'] = path
        elif kind == 'plot_detector' and f.get('detector_id'):
            det_pngs[f['detector_id']] = path
        elif kind == 'json':
            key = name.replace('.ope.json', '_json').replace('.json', '_json') if name else 'json'
            artifacts[key] = path
    if det_pngs:
        artifacts['detector_pngs'] = det_pngs

    budget = res.get('budget') or {}
    det_metrics = [
        dict(
            id=d['detector_id'],
            hits=int(d.get('count', 0)),
            weight=_round_opt(d.get('weight'), 6),
            rms_radius_mm=_round_opt(d.get('rms_radius_mm'), 6),
            r80_mm=_round_opt(d.get('r80_mm'), 6),
        )
        for d in (res.get('detectors') or [])
    ]
    interf_metrics = [
        dict(
            detector_id=x['detector_id'],
            wavelength_nm=float(x['wavelength_nm']),
            mode=x.get('spatial_coherence'),
            coherent_power=_round_opt(x.get('coherent_total_power'), 6),
            visibility=_round_opt(x.get('fringe_visibility'), 5),
            truncation_status=(x.get('truncation_audit') or {}).get('status'),
            operators=sorted({op['operator'] for op in x.get('channel_operators', [])}),
            **(
                dict(
                    undersampled_stray_count=len(x['undersampled_stray_branches']),
                    undersampled_stray_power=_round_opt((x.get('truncation_audit') or {}).get('undersampled_stray_power'), 8),
                )
                if x.get('undersampled_stray_branches')
                else {}
            ),
        )
        for x in (res.get('interference') or [])
    ]

    out: dict[str, Any] = dict(
        schema='ope-mcp-inspect-summary-v1',
        model=dict(
            id=res.get('model_id'),
            name=res.get('model_name'),
            surfaces_count=res.get('surfaces_count'),
            coherence_used=res.get('coherence_mode_used'),
        ),
        verification_tiers=res.get('verification_tiers'),
        quality=res.get('quality'),
        checks=res.get('checks'),
        key_metrics=dict(
            transmission_efficiency=_round_opt(budget.get('transmission_efficiency'), 6),
            closure_error=budget.get('closure_error'),
            detectors=det_metrics,
            interference=interf_metrics,
            performance=res.get('performance_summary'),
        ),
        artifacts=artifacts,
    )
    geo_findings = (res.get('geometry_audit') or {}).get('findings') or []
    if geo_findings:
        out['geometry_findings'] = [
            dict(
                severity=f.get('severity'),
                code=f.get('code'),
                surface_id=f.get('surface_id'),
                message=f.get('message'),
            )
            for f in geo_findings
        ]
    if res.get('zero_hit_diagnostics'):
        out['zero_hit_diagnostics'] = [
            dict(
                detector_id=z['detector_id'],
                last_surface_id=z.get('last_surface_id'),
                miss_distance_mm=z.get('miss_distance_mm'),
                suggested_fix=z.get('suggested_fix'),
            )
            for z in res['zero_hit_diagnostics']
        ]
    return out


def _compact_convergence_response(res: dict[str, Any], written_path: str | None = None) -> dict[str, Any]:
    """Build a compact structured convergence summary without duplicating full Markdown."""
    out: dict[str, Any] = dict(
        schema='ope-mcp-convergence-summary-v1',
        status=res.get('status'),
        converged=res.get('converged'),
        detector_id=res.get('detector_id'),
        spatial_coherence=res.get('spatial_coherence'),
        recommended_max_events=res.get('recommended_max_events'),
        reason=res.get('reason'),
        steps=[
            dict(
                max_events=s['max_events'],
                routes=s['route_count'],
                coherent_power=_round_opt(s.get('coherent_total_power'), 6),
                visibility=_round_opt(s.get('fringe_visibility'), 5),
                delta_power_rel=_round_opt(s.get('delta_power_rel'), 6),
                rms_phase_diff_rad=_round_opt(s.get('rms_phase_diff_rad'), 6),
                passivity_ok=s.get('passivity_ok'),
            )
            for s in (res.get('steps') or [])
        ],
    )
    if written_path:
        out['written_path'] = written_path
    return out


_TOOLS_BY_NAME: dict[str, dict[str, Any]] = {t['name']: t for t in TOOLS}


class McpArgumentError(ValueError):
    """Structured preflight error raised when MCP tool arguments violate inputSchema."""

    def __init__(self, code: str, message: str, **details: Any):
        super().__init__(message)
        self.code = code
        self.details = details

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {'_mcp_tool_error': True, 'code': self.code, 'message': str(self)}
        payload.update({k: v for k, v in self.details.items() if v is not None})
        return payload


def _opt_bool(args: dict[str, Any], key: str, default: bool) -> bool:
    val = args.get(key)
    return default if val is None else bool(val)


def _opt_str(args: dict[str, Any], key: str, default: str) -> str:
    val = args.get(key)
    return default if val is None else str(val)


def _opt_int(args: dict[str, Any], key: str, default: int) -> int:
    val = args.get(key)
    return default if val is None else int(val)


def _opt_float(args: dict[str, Any], key: str, default: float) -> float:
    val = args.get(key)
    return default if val is None else float(val)


def _check_json_value(tool_name: str, arg_name: str, val: Any, schema: dict[str, Any]) -> None:
    ptype = schema.get('type')
    if ptype == 'string':
        if not isinstance(val, str):
            raise McpArgumentError(
                'MCP_INVALID_ARGUMENTS',
                f"{tool_name}: argument '{arg_name}' must be a string, got {type(val).__name__}.",
                tool=tool_name,
                argument=arg_name,
                expected_type='string',
                received_type=type(val).__name__,
            )
    elif ptype == 'boolean':
        if not isinstance(val, bool):
            hint = (
                f"Pass a JSON boolean (true/false) for '{arg_name}', not string {val!r}."
                if isinstance(val, str)
                else f"Pass a JSON boolean (true/false) for '{arg_name}'."
            )
            raise McpArgumentError(
                'MCP_INVALID_ARGUMENTS',
                f"{tool_name}: argument '{arg_name}' must be a boolean, got {type(val).__name__} ({val!r}).",
                tool=tool_name,
                argument=arg_name,
                expected_type='boolean',
                received_type=type(val).__name__,
                hint=hint,
            )
    elif ptype == 'integer':
        if isinstance(val, bool) or not isinstance(val, int):
            raise McpArgumentError(
                'MCP_INVALID_ARGUMENTS',
                f"{tool_name}: argument '{arg_name}' must be an integer, got {type(val).__name__} ({val!r}).",
                tool=tool_name,
                argument=arg_name,
                expected_type='integer',
                received_type=type(val).__name__,
            )
    elif ptype == 'number':
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise McpArgumentError(
                'MCP_INVALID_ARGUMENTS',
                f"{tool_name}: argument '{arg_name}' must be a finite number, got {type(val).__name__} ({val!r}).",
                tool=tool_name,
                argument=arg_name,
                expected_type='number',
                received_type=type(val).__name__,
            )
    elif ptype == 'object':
        if not isinstance(val, dict):
            raise McpArgumentError(
                'MCP_INVALID_ARGUMENTS',
                f"{tool_name}: argument '{arg_name}' must be a JSON object, got {type(val).__name__}.",
                tool=tool_name,
                argument=arg_name,
                expected_type='object',
                received_type=type(val).__name__,
            )
    elif ptype == 'array':
        if not isinstance(val, (list, tuple)):
            raise McpArgumentError(
                'MCP_INVALID_ARGUMENTS',
                f"{tool_name}: argument '{arg_name}' must be an array, got {type(val).__name__}.",
                tool=tool_name,
                argument=arg_name,
                expected_type='array',
                received_type=type(val).__name__,
            )
        min_items = schema.get('minItems')
        max_items = schema.get('maxItems')
        if min_items is not None and len(val) < int(min_items):
            raise McpArgumentError(
                'MCP_INVALID_ARGUMENTS',
                f"{tool_name}: argument '{arg_name}' requires at least {min_items} item(s), got {len(val)}.",
                tool=tool_name,
                argument=arg_name,
                min_items=int(min_items),
                received_length=len(val),
            )
        if max_items is not None and len(val) > int(max_items):
            raise McpArgumentError(
                'MCP_INVALID_ARGUMENTS',
                f"{tool_name}: argument '{arg_name}' accepts at most {max_items} item(s), got {len(val)}.",
                tool=tool_name,
                argument=arg_name,
                max_items=int(max_items),
                received_length=len(val),
            )
        item_schema = schema.get('items')
        if isinstance(item_schema, dict):
            for idx, item in enumerate(val):
                _check_json_value(tool_name, f'{arg_name}[{idx}]', item, item_schema)

    allowed = schema.get('enum')
    if allowed is not None and val not in allowed:
        matches = difflib.get_close_matches(str(val), [str(x) for x in allowed], n=3, cutoff=0.4)
        raise McpArgumentError(
            'MCP_INVALID_ARGUMENTS',
            f"{tool_name}: invalid value {val!r} for '{arg_name}'. Allowed values: {list(allowed)}.",
            tool=tool_name,
            argument=arg_name,
            allowed_values=list(allowed),
            did_you_mean=matches or None,
            hint=f"Choose one of {list(allowed)} for '{arg_name}'.",
        )


def _validate_tool_args(name: str, args: Any) -> dict[str, Any]:
    tool = _TOOLS_BY_NAME.get(name)
    if tool is None:
        matches = difflib.get_close_matches(str(name), list(_TOOLS_BY_NAME), n=3, cutoff=0.4)
        raise McpArgumentError(
            'MCP_UNKNOWN_TOOL',
            f'Unknown MCP tool: {name!r}.',
            tool=name,
            did_you_mean=matches or None,
            available_tools=list(_TOOLS_BY_NAME),
            hint='Call tools/list to inspect available OPE MCP tools.',
        )
    if not isinstance(args, dict):
        raise McpArgumentError(
            'MCP_INVALID_ARGUMENTS',
            f"{name}: arguments must be a JSON object, got {type(args).__name__}.",
            tool=name,
            expected_type='object',
            received_type=type(args).__name__,
        )

    schema = tool.get('inputSchema') or {}
    props = schema.get('properties') or {}
    required = list(schema.get('required') or [])

    unknown = [k for k in args if k not in props]
    if unknown:
        suggestions = {
            k: difflib.get_close_matches(k, list(props), n=3, cutoff=0.45)
            for k in unknown
        }
        suggestions = {k: v for k, v in suggestions.items() if v}
        raise McpArgumentError(
            'MCP_INVALID_ARGUMENTS',
            f"{name}: unrecognized argument(s): {unknown}.",
            tool=name,
            unknown_arguments=unknown,
            did_you_mean=suggestions or None,
            valid_arguments=list(props),
            hint=(
                f"Did you mean {suggestions}? Check tools/list schema for {name}."
                if suggestions
                else f"Allowed arguments for {name}: {list(props)}."
            ),
        )

    missing = [k for k in required if k not in args or args[k] is None]
    if missing:
        raise McpArgumentError(
            'MCP_MISSING_ARGUMENT',
            f"{name}: missing required argument(s): {missing}.",
            tool=name,
            missing_required=missing,
            required_arguments=required,
            hint=f"Provide required argument(s) {missing} when calling {name}.",
        )

    for k, v in args.items():
        if v is None:
            continue
        _check_json_value(name, k, v, props[k])
    return args


def _ensure_not_exists(path: Path, force: bool) -> None:
    if path.exists() and not force:
        raise FileExistsError(f'Output exists; pass force=true or choose a new path: {path}')


def _tool_capabilities(args: dict[str, Any], pol: WorkspacePolicy, ctx: dict[str, Any]) -> dict[str, Any]:
    from .api import capabilities
    summary = _opt_str(args, 'detail', 'summary') == 'summary'
    caps = capabilities(summary=summary)
    caps['workspace_policy'] = pol.to_dict()
    return caps


def _tool_create_from_template(args: dict[str, Any], pol: WorkspacePolicy, ctx: dict[str, Any]) -> dict[str, Any]:
    from .api import examples
    from .api_cli import write as atomic_write
    tid = args['template_id']
    force = _opt_bool(args, 'force', False)
    out_p = pol.resolve_write(args['out_path'])
    model = examples(tid, fmt='model')
    out = atomic_write(str(out_p), json.dumps(model, ensure_ascii=True, indent=2) + '\n', force)
    return dict(template_id=tid, model_name=model.get('name'), elements=[e['id'] for e in model['elements']], written=out)


def _tool_convert_zmx(args: dict[str, Any], pol: WorkspacePolicy, ctx: dict[str, Any]) -> dict[str, Any]:
    from .agent_tools import load_model_or_zmx
    from .api_cli import write as atomic_write
    from .exchange_cli import _run_build_zemax
    from .exchange_publish import publish_zmx
    from .interchange import from_ope, validate as validate_exchange

    direction = args['direction']
    force = _opt_bool(args, 'force', False)
    engine = _opt_str(args, 'engine', 'auto')
    agf = str(pol.resolve_read(args['agf_dir'])) if args.get('agf_dir') else None

    if direction == 'zmx_to_nonseq' and args.get('input_paths'):
        inp: Any = [pol.resolve_read(p_it) for p_it in args['input_paths']]
    else:
        if not args.get('input_path'):
            raise ValueError(f'ope_convert_zmx direction={direction!r} requires input_path')
        inp = pol.resolve_read(args['input_path'])

    if direction in ('inspect_zmx', 'split_configs', 'strip_ignored', 'zmx_to_ope'):
        if Path(inp).suffix.lower() != '.zmx':
            raise ValueError(
                f"ope_convert_zmx direction={direction!r} requires a .zmx input file, got {Path(inp).name!r}. "
                "For .ope.json / ope-lens-exchange-v1 JSON export, use direction='ope_to_zmx'."
            )
    if direction in ('ope_to_zmx', 'ope_to_zmx_nsc') and Path(inp).suffix.lower() == '.zmx':
        raise ValueError(
            f"ope_convert_zmx direction={direction!r} requires a .ope.json or ope-lens-exchange-v1 JSON file, got {Path(inp).name!r}. "
            "To inspect or import a .zmx file, use direction='inspect_zmx' or direction='zmx_to_ope'."
        )

    if direction == 'inspect_zmx':
        from .zemax_file import inspect_zmx_summary
        summary = inspect_zmx_summary(inp, agf_dir=agf, engine='text' if engine == 'auto' else engine)
        if args.get('out_path'):
            out_p = pol.resolve_write(args['out_path'])
            _ensure_not_exists(out_p, force)
            summary['written'] = atomic_write(str(out_p), json.dumps(summary, ensure_ascii=True, indent=2) + '\n', force)
        return summary

    if direction == 'split_configs':
        from .zemax_file import split_zmx_configs
        target_dir = args.get('out_dir') or args.get('out_path')
        if not target_dir:
            raise ValueError('ope_convert_zmx direction="split_configs" requires out_dir')
        out_d = pol.resolve_write(target_dir)
        return split_zmx_configs(
            inp,
            out_d,
            configs=args.get('configs'),
            strip_ignored=_opt_bool(args, 'strip_ignored', True),
            keep_raw=_opt_bool(args, 'keep_raw', False),
            agf_dir=agf,
            engine='text' if engine == 'auto' else engine,
            force=force,
        )

    if direction == 'strip_ignored':
        from .zemax_file import strip_ignored_zmx_surfaces
        if not args.get('out_path'):
            raise ValueError('ope_convert_zmx direction="strip_ignored" requires out_path')
        out_p = pol.resolve_write(args['out_path'])
        _ensure_not_exists(out_p, force)
        cfg_arg = int(args['config']) if args.get('config') is not None else None
        return strip_ignored_zmx_surfaces(
            inp,
            out_p,
            config=cfg_arg,
            agf_dir=agf,
            engine='text' if engine == 'auto' else engine,
            force=force,
        )

    if not args.get('out_path'):
        raise ValueError(f'ope_convert_zmx direction={direction!r} requires out_path')
    out_p = pol.resolve_write(args['out_path'])
    _ensure_not_exists(out_p, force)

    if direction == 'zmx_to_ope':
        cfg_arg = int(args['config']) if args.get('config') is not None else None
        model = load_model_or_zmx(
            inp,
            config=cfg_arg,
            agf_dir=agf,
            engine=engine,
            apply_zmx_coatings=_opt_bool(args, 'apply_zmx_coatings', True),
        )
        aud = (model.get('metadata') or {}).get('geometry_audit') or {}
        written = atomic_write(str(out_p), json.dumps(model, ensure_ascii=True, indent=2) + '\n', force)
        return dict(
            direction=direction,
            path=written['path'],
            bytes=written['bytes'],
            elements=len(model.get('elements', [])),
            coating_transfer=model['metadata']['coating_transfer'],
            **({'aperture_healing': model['metadata']['aperture_healing']} if model['metadata'].get('aperture_healing') else {}),
            geometry_audit=dict(
                status=aud.get('status'),
                chief_ray_reached_detector=aud.get('chief_ray_reached_detector'),
                findings_count=len(aud.get('findings') or []),
                findings=[
                    dict(severity=f.get('severity'), code=f.get('code'), surface_id=f.get('surface_id'), message=f.get('message'))
                    for f in (aud.get('findings') or [])
                ],
            ),
        )

    if direction == 'zmx_to_nonseq':
        from .zemax_file import merge_zmx_configs_to_nonseq
        model = merge_zmx_configs_to_nonseq(
            inp,
            configs=args.get('configs'),
            agf_dir=agf,
            engine=engine,
            detector_placement=_opt_str(args, 'detector_placement', 'behind_source'),
            detector_offset_mm=_opt_float(args, 'detector_offset_mm', 10.0),
            detector_pixels=_opt_int(args, 'detector_pixels', 64),
            max_events=_opt_int(args, 'max_events', 16),
            exclude_surface_ids=args.get('exclude_surface_ids'),
            include_conflicting_mirrors=_opt_bool(args, 'include_conflicting_mirrors', False),
            surface_reflectances=args.get('surface_reflectances'),
            ar_upstream=_opt_bool(args, 'ar_upstream', False),
            surface_coatings=args.get('surface_coatings'),
            apply_zmx_coatings=_opt_bool(args, 'apply_zmx_coatings', True),
        )
        aud = (model.get('metadata') or {}).get('geometry_audit') or {}
        md = (model.get('metadata') or {}).get('merge_diagnostics') or {}
        ct = (model.get('metadata') or {}).get('coating_transfer')
        written = atomic_write(str(out_p), json.dumps(model, ensure_ascii=True, indent=2) + '\n', force)
        return dict(
            direction=direction,
            path=written['path'],
            bytes=written['bytes'],
            mode=model.get('mode'),
            elements=len(model.get('elements', [])),
            **({'coating_transfer': ct} if ct is not None else {}),
            merge_diagnostics=md,
            geometry_audit=dict(
                status=aud.get('status'),
                fields_audited=aud.get('fields_audited'),
                rays_audited=aud.get('rays_audited'),
                branches_audited=aud.get('branches_audited'),
                findings_count=len(aud.get('findings') or []),
            ),
        )

    if direction == 'ope_to_zmx_nsc':
        from .zmx_nsc import compile_ope_to_nsc_spec, export_ope_to_zmx_nsc
        doc = json.loads(inp.read_text(encoding='utf-8-sig'))
        ctx['loaded_doc'] = doc
        src_hw = float(args['source_half_width_mm']) if args.get('source_half_width_mm') is not None else None
        det_hw = float(args['detector_half_width_mm']) if args.get('detector_half_width_mm') is not None else None
        spec_kw = dict(
            analysis_rays=int(args.get('analysis_rays', 100000)),
            source_half_width_mm=src_hw,
            source_half_height_mm=src_hw,
            detector_half_width_mm=det_hw,
            detector_half_height_mm=det_hw,
            detector_pixels=int(args['detector_pixels']) if args.get('detector_pixels') is not None else None,
            strict=_opt_bool(args, 'strict', False),
        )
        if _opt_bool(args, 'spec_only', False):
            spec = compile_ope_to_nsc_spec(doc, **spec_kw)
            atomic_write(str(out_p), json.dumps(spec, ensure_ascii=True, indent=2) + '\n', force)
            return dict(
                direction=direction,
                path=str(out_p.resolve()),
                schema=spec['schema'],
                objects_count=len(spec['objects']),
                coating_transfer=spec['coating_transfer'],
                warnings=spec['warnings'],
            )
        res = export_ope_to_zmx_nsc(
            doc,
            out_p,
            trace=_opt_bool(args, 'trace_nsc', False),
            zrd_summary=_opt_bool(args, 'zrd_summary', False),
            force=force,
            **spec_kw,
        )
        out_res = dict(
            direction=direction,
            path=res['path'],
            engine=res['engine'],
            saved_model_reopen_checked=res['saved_model_reopen_checked'],
            objects_count=res['objects_count'],
            coating_transfer=res['coating_transfer'],
            warnings=res['warnings'],
        )
        if res.get('ray_trace'):
            out_res['ray_trace'] = res['ray_trace']
            out_res['detectors'] = res['detectors']
        if res.get('zrd_routes'):
            out_res['zrd_routes'] = dict(
                launched_rays=res['zrd_routes']['launched_rays'],
                total_routes=res['zrd_routes']['total_routes'],
                total_detected_power=res['zrd_routes']['total_detected_power'],
                top_routes=res['zrd_routes']['routes'][:10],
            )
        return out_res

    # direction == 'ope_to_zmx': accepts either an OPE model or an intermediate ope-lens-exchange-v1 JSON
    doc = json.loads(inp.read_text(encoding='utf-8-sig'))
    ctx['loaded_doc'] = doc
    if isinstance(doc, dict) and doc.get('schema_version') == 'ope-lens-exchange-v1':
        validate_exchange(doc)
        ex = doc
    else:
        allow_ext = (
            bool(args['allow_extended'])
            if args.get('allow_extended') is not None
            else (engine in ('text', 'auto'))
        )
        ex = from_ope(doc, stop_id=args.get('stop_id'), allow_extended=allow_ext)
    built = publish_zmx(
        out_p,
        ex,
        _run_build_zemax,
        engine=engine,
        agf_dir=agf,
        force=force,
        strict=_opt_bool(args, 'strict', False),
    )
    return dict(
        direction=direction,
        path=str(out_p.resolve()),
        coating_transfer=built['coating_transfer'],
        **({'merit_function_transfer': built['merit_function_transfer']} if 'merit_function_transfer' in built else {}),
        engine=built.get('engine', 'zosapi-native'),
        saved_model_reopen_checked=bool(built.get('saved_model_reopen_checked', True)),
        surfaces=len(ex.get('rows', [])),
    )


def _tool_audit_geometry(args: dict[str, Any], pol: WorkspacePolicy, ctx: dict[str, Any]) -> dict[str, Any]:
    from .agent_tools import audit_optical_geometry
    inp = pol.resolve_read(args['input_path'])
    cfg_arg = int(args['config']) if args.get('config') is not None else None
    agf = str(pol.resolve_read(args['agf_dir'])) if args.get('agf_dir') else None
    aud = audit_optical_geometry(inp, config=cfg_arg, agf_dir=agf, engine=_opt_str(args, 'engine', 'auto'))
    if _opt_str(args, 'detail', 'compact') == 'full':
        return aud
    return dict(
        schema='ope-mcp-geometry-audit-v1',
        status=aud['status'],
        mode=aud.get('mode'),
        surfaces_count=aud.get('surfaces_count'),
        fields_audited=aud.get('fields_audited'),
        rays_audited=aud.get('rays_audited'),
        branches_audited=aud.get('branches_audited'),
        chief_ray_reached_detector=aud.get('chief_ray_reached_detector'),
        marginal_ray_summary=aud.get('marginal_ray_summary'),
        field_audits=aud.get('field_audits', []),
        branch_audits=aud.get('branch_audits', []),
        findings=aud.get('findings', []),
    )


def _tool_patch_model(args: dict[str, Any], pol: WorkspacePolicy, ctx: dict[str, Any]) -> dict[str, Any]:
    from .api_cli import patch as apply_patch, write as atomic_write
    force = _opt_bool(args, 'force', False)
    inp = pol.resolve_read(args['input_path'])
    loaded_doc = json.loads(inp.read_text(encoding='utf-8-sig'))
    ctx['loaded_doc'] = loaded_doc

    changes: list[dict[str, Any]] = []
    for k, v in (args.get('updates') or {}).items():
        changes.append(dict(op='replace', path=k, value=v))
    for rem_path in (args.get('removals') or ()):
        changes.append(dict(op='remove', path=rem_path))
    for op_item in (args.get('operations') or ()):
        changes.append(dict(op_item))
    if not changes:
        raise ValueError('ope_patch_model requires at least one entry in updates, removals, or operations')

    patched = apply_patch(loaded_doc, changes)
    if args.get('out_path'):
        out_p = pol.resolve_write(args['out_path'])
        derived = False
    else:
        out_p = pol.derive_new_path(inp, 'patched')
        derived = True
    written = atomic_write(str(out_p), json.dumps(patched, ensure_ascii=True, indent=2) + '\n', force)
    return dict(
        path=written['path'],
        source_path=str(inp),
        created_new_file=derived or (out_p != inp),
        valid=True,
        applied_operations=len(changes),
        elements=[e['id'] for e in patched.get('elements', [])],
    )


def _tool_inspect_system(args: dict[str, Any], pol: WorkspacePolicy, ctx: dict[str, Any]) -> dict[str, Any]:
    from .agent_tools import inspect_system
    force = _opt_bool(args, 'force', False)
    inp = pol.resolve_read(args['input_path'])
    out_d = pol.resolve_write(args['out_dir'])
    cfg_arg = int(args['config']) if args.get('config') is not None else None
    agf = str(pol.resolve_read(args['agf_dir'])) if args.get('agf_dir') else None
    res = inspect_system(
        inp,
        out_dir=out_d,
        coherence=_opt_str(args, 'coherence', 'auto'),
        run_performance=_opt_bool(args, 'run_performance', True),
        render_plots=_opt_bool(args, 'render_plots', True),
        check_convergence=_opt_bool(args, 'check_convergence', False),
        config=cfg_arg,
        agf_dir=agf,
        engine=_opt_str(args, 'engine', 'auto'),
        apply_zmx_coatings=_opt_bool(args, 'apply_zmx_coatings', True),
        force=force,
    )
    if _opt_str(args, 'detail', 'compact') == 'full':
        return res
    return _compact_inspect_response(res)


def _tool_add_element(args: dict[str, Any], pol: WorkspacePolicy, ctx: dict[str, Any]) -> dict[str, Any]:
    from .agent_tools import add_element
    from .api_cli import write as atomic_write
    force = _opt_bool(args, 'force', False)
    inp = pol.resolve_read(args['input_path'])
    loaded_doc = json.loads(inp.read_text(encoding='utf-8-sig'))
    ctx['loaded_doc'] = loaded_doc
    pass_keys = (
        'elem_type', 'elem_id', 'name', 'after', 'spacing_mm', 'branch', 'tilt_deg',
        'diameter_mm', 'width_mm', 'height_mm', 'thickness_mm', 'focal_mm',
        'radius1_mm', 'radius2_mm', 'radius_mm', 'conic', 'profile',
        'material', 'index', 'inline', 'direction_filter',
        'coating', 'coating_front', 'coating_back',
        'wedge_x_deg', 'wedge_y_deg',
        'reflectance', 'transmittance', 'opening_mm',
        'grooves_mm', 'order', 'groove_angle_deg', 'grating_mode',
        'coherent_grating', 'te_efficiency', 'tm_efficiency', 'te_phase_rad', 'tm_phase_rad',
        'orders', 'vls_coeffs', 'phase_poly', 'phase_origin_rad', 'scattering_table', 'zones',
        'jones_kind', 'axis_deg', 'fast_axis_deg', 'retardance_waves', 'retardance_rad',
        'waveplate_type', 'angle_deg', 'phase_rad', 'jones_matrix', 'reciprocal',
        'pixels_x', 'pixels_y',
    )
    kwargs = {k: args[k] for k in pass_keys if k in args and args[k] is not None}
    res = add_element(loaded_doc, **kwargs)
    if args.get('out_path'):
        out_p = pol.resolve_write(args['out_path'])
        derived = False
    else:
        out_p = pol.derive_new_path(inp, f"add_{res['added']['id']}")
        derived = True
    written = atomic_write(str(out_p), json.dumps(res['model'], ensure_ascii=True, indent=2) + '\n', force)
    return dict(
        path=written['path'],
        source_path=str(inp),
        created_new_file=derived or (out_p != inp),
        added=res['added'],
        elements=[e['id'] for e in res['model']['elements']],
    )


def _tool_auto_focus(args: dict[str, Any], pol: WorkspacePolicy, ctx: dict[str, Any]) -> dict[str, Any]:
    from .agent_tools import auto_focus_detector
    from .api_cli import write as atomic_write
    force = _opt_bool(args, 'force', False)
    inp = pol.resolve_read(args['input_path'])
    loaded_doc = json.loads(inp.read_text(encoding='utf-8-sig'))
    ctx['loaded_doc'] = loaded_doc
    res = auto_focus_detector(
        loaded_doc,
        detector_id=args.get('detector_id'),
        defocus_mm=_opt_float(args, 'defocus_mm', 0.0),
        tilt_deg=args.get('tilt_deg') if args.get('tilt_deg') is not None else [0.0, 0.0, 0.0],
        align_normal=_opt_bool(args, 'align_normal', True),
    )
    if args.get('out_path'):
        out_p = pol.resolve_write(args['out_path'])
        derived = False
    else:
        out_p = pol.derive_new_path(inp, 'focused')
        derived = True
    written = atomic_write(str(out_p), json.dumps(res['model'], ensure_ascii=True, indent=2) + '\n', force)
    out = {k: v for k, v in res.items() if k != 'model'}
    out['path'] = written['path']
    out['source_path'] = str(inp)
    out['created_new_file'] = derived or (out_p != inp)
    return out


def _tool_check_coherent_convergence(args: dict[str, Any], pol: WorkspacePolicy, ctx: dict[str, Any]) -> dict[str, Any]:
    from .agent_tools import load_model_or_zmx
    from .api_cli import write as atomic_write
    from .interferometry import check_coherent_convergence
    from .postprocess import format_markdown
    force = _opt_bool(args, 'force', False)
    inp = pol.resolve_read(args['input_path'])
    loaded_doc = load_model_or_zmx(inp)
    ctx['loaded_doc'] = loaded_doc
    res = check_coherent_convergence(
        loaded_doc,
        detector_id=args.get('detector_id'),
        spatial_coherence=_opt_str(args, 'coherence', 'coherent'),
        event_steps=args.get('event_steps'),
        max_events_cap=_opt_int(args, 'max_events_cap', 24),
        tol_power=_opt_float(args, 'tol_power', 1e-3),
        tol_visibility=_opt_float(args, 'tol_visibility', 2e-3),
        tol_intensity_l2=_opt_float(args, 'tol_intensity_l2', 5e-3),
        tol_phase_rad=_opt_float(args, 'tol_phase_rad', 0.05),
    )
    written_path = None
    if args.get('out_path'):
        out_p = pol.resolve_write(args['out_path'])
        payload = (
            format_markdown(res)
            if str(out_p).lower().endswith('.md')
            else (json.dumps(res, ensure_ascii=True, indent=2, allow_nan=False) + '\n')
        )
        written_path = atomic_write(str(out_p), payload, force)['path']
    if _opt_str(args, 'detail', 'compact') == 'full':
        full = dict(res, markdown_report=format_markdown(res))
        if written_path:
            full['written_path'] = written_path
        return full
    return _compact_convergence_response(res, written_path=written_path)


def _tool_render_plots(args: dict[str, Any], pol: WorkspacePolicy, ctx: dict[str, Any]) -> dict[str, Any]:
    from .render import planned_render_paths, render_any
    force = _opt_bool(args, 'force', False)
    inp = pol.resolve_read(args['input_path'])
    target_p = pol.resolve_write(args['out_target'])
    doc = json.loads(inp.read_text(encoding='utf-8-sig'))
    ctx['loaded_doc'] = doc
    planned = [pol.resolve_write(fp) for fp in planned_render_paths(doc, target_p, detector_id=args.get('detector_id'))]
    if not force:
        existing = [fp for fp in planned if fp.exists()]
        if existing:
            raise FileExistsError(
                'Output file(s) exist inside target; pass force=true or choose a new path: '
                + ', '.join(str(x) for x in existing)
            )
    files = render_any(
        doc,
        target_p,
        detector_id=args.get('detector_id'),
        projection=_opt_str(args, 'projection', 'auto'),
        overwrite=force,
    )
    return dict(rendered=files)


def _tool_propagate_asr(args: dict[str, Any], pol: WorkspacePolicy, ctx: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    from .asr_diffraction import focus_debye_vector_asr, grid_axes, propagate_scalar_asr
    force = _opt_bool(args, 'force', False)
    plot_p = pol.resolve_write(args['out_plot_path']) if args.get('out_plot_path') else None
    if plot_p is not None:
        _ensure_not_exists(plot_p, force)
    mode = args['mode']
    lam = float(args['wavelength_nm'])
    idx = _opt_float(args, 'index', 1.0)
    tilt_raw = args.get('tilt_deg') if args.get('tilt_deg') is not None else [0.0, 30.0, 0.0]
    tilt = tuple(float(x) for x in tilt_raw)
    res_n = _opt_int(args, 'grid_res', 128)
    if mode == 'scalar_gaussian':
        w0 = _opt_float(args, 'waist_mm', 0.2)
        dx = (5.0 * w0) / res_n
        xg, yg = grid_axes(res_n, res_n, dx, dx)
        xx, yy = np.meshgrid(xg, yg)
        U0 = np.exp(-(xx ** 2 + yy ** 2) / (w0 ** 2)).astype(np.complex128)
        out = propagate_scalar_asr(U0, dx, dx, lam, index=idx, z_mm=_opt_float(args, 'z_mm', 20.0), tilt_deg=tilt)
        U_f = out['field']
        summary: dict[str, Any] = dict(
            mode=mode,
            input_power=out['input_power'],
            output_power=out['output_power'],
            peak_intensity=float(np.max(np.abs(U_f) ** 2)),
            spectral_grid=list(out['spectral_grid']),
        )
        if plot_p is not None:
            from .render import render_wave
            wave_doc = dict(
                grid=dict(nx=U_f.shape[1], ny=U_f.shape[0], dx_mm=out['dx_mm'], dy_mm=out['dy_mm']),
                metrics=dict(power=out['output_power']),
                field=dict(re=U_f.real.ravel().tolist(), im=U_f.imag.ravel().tolist()),
            )
            summary['plot'] = render_wave(wave_doc, plot_p)
        return summary
    foc = focus_debye_vector_asr(
        wavelength_nm=lam,
        na=_opt_float(args, 'na', 0.9),
        index=idx,
        focal_mm=_opt_float(args, 'focal_mm', 2.0),
        pupil_res=res_n | 1,
        tilt_deg=tilt,
        out_res=101,
    )
    summary = dict(
        mode=mode,
        input_power=foc['input_power'],
        captured_power=foc['captured_power'],
        peak_Ex2=float(np.max(np.abs(foc['Ex']) ** 2)),
        peak_Ey2=float(np.max(np.abs(foc['Ey']) ** 2)),
        peak_Ez2=float(np.max(np.abs(foc['Ez']) ** 2)),
    )
    if plot_p is not None:
        from .render import render_wave
        amp_tot = np.sqrt(foc['intensity']) * np.exp(1j * np.angle(foc['Ex']))
        wave_doc = dict(
            grid=dict(nx=amp_tot.shape[1], ny=amp_tot.shape[0], dx_mm=foc['dx_mm'], dy_mm=foc['dy_mm']),
            metrics=dict(power=foc['captured_power']),
            field=dict(re=amp_tot.real.ravel().tolist(), im=amp_tot.imag.ravel().tolist()),
        )
        summary['plot'] = render_wave(wave_doc, plot_p)
    return summary


def _tool_compensate_wavefront(args: dict[str, Any], pol: WorkspacePolicy, ctx: dict[str, Any]) -> dict[str, Any]:
    from .agent_tools import load_model_or_zmx
    from .api import execute
    from .api_cli import write as atomic_write
    force = _opt_bool(args, 'force', False)
    inp = pol.resolve_read(args['input_path'])
    out_m = pol.resolve_write(args['out_model_path']) if args.get('out_model_path') else None
    if out_m is not None:
        _ensure_not_exists(out_m, force)
    loaded_doc = load_model_or_zmx(inp)
    ctx['loaded_doc'] = loaded_doc
    opts = {key:args[key] for key in COMPENSATION_OPTIONS if key in args and key!='basis'}
    comp = execute('compensate', loaded_doc, opts)
    written_model = None
    if out_m is not None:
        if not comp.get('compensated_model'):
            raise RuntimeError(f"Compensated model was not generated for actuator={comp.get('actuator')!r}; refused to silently skip out_model_path")
        written_model = atomic_write(str(out_m), json.dumps(comp['compensated_model'], ensure_ascii=True, indent=2) + '\n', force)['path']
    compact_comp = {
        k: v for k, v in comp.items()
        if k not in ('compensated_model', 'document', 'execution')
    }
    if written_model:
        compact_comp['out_model_path'] = written_model
    return compact_comp


def _tool_analyze_interferometry(args: dict[str, Any], pol: WorkspacePolicy, ctx: dict[str, Any]) -> dict[str, Any]:
    from .agent_tools import analyze_interferometry_tool
    force = _opt_bool(args, 'force', False)
    inp = pol.resolve_read(args['input_path']) if args.get('input_path') else None
    inps = [pol.resolve_read(p_it) for p_it in args['input_paths']] if args.get('input_paths') else None
    agf = str(pol.resolve_read(args['agf_dir'])) if args.get('agf_dir') else None
    out_p = pol.resolve_write(args['out_path']) if args.get('out_path') else None
    plot_p = pol.resolve_write(args['out_plot_path']) if args.get('out_plot_path') else None
    if out_p is not None:
        _ensure_not_exists(out_p, force)
    if plot_p is not None:
        _ensure_not_exists(plot_p, force)
    pass_keys = (
        'configs', 'amplitudes', 'phase_offsets_rad', 'detector_id', 'field_id',
        'wavelength_nm', 'grid_size', 'u_bounds_mm', 'v_bounds_mm', 'remove_mean_tilt',
        'samples_x', 'coherence', 'superposition_mode', 'aperture_mode', 'analyzer_angles_deg', 'jones_uv',
        'include_routes', 'exclude_routes', 'wavelength_index', 'field_index', 'max_routes',
        'route_weights', 'route_phases_rad', 'wavelength_sweep_nm',
        'zero_pad_factor', 'top_peaks', 'engine',
    )
    kw = {k: args[k] for k in pass_keys if k in args and args[k] is not None}
    return analyze_interferometry_tool(
        args['mode'],
        input_path=inp,
        input_paths=inps,
        agf_dir=agf,
        out_path=out_p,
        out_plot_path=plot_p,
        force=force,
        **kw,
    )


def _tool_source(args, pol, ctx):
    from .source_tools import run_files
    return run_files(pol.resolve_read(args['input_path']), settings=args.get('settings'),
                     samples_out=pol.resolve_write(args['samples_out']) if args.get('samples_out') else None,
                     csv_path=pol.resolve_read(args['csv_path']) if args.get('csv_path') else None,
                     model_out=pol.resolve_write(args['out_path']) if args.get('out_path') else None,
                     force=_opt_bool(args, 'force', False))


_TOOL_HANDLERS = {
    'ope_source': _tool_source,
    'ope_capabilities': _tool_capabilities,
    'ope_create_from_template': _tool_create_from_template,
    'ope_convert_zmx': _tool_convert_zmx,
    'ope_audit_geometry': _tool_audit_geometry,
    'ope_patch_model': _tool_patch_model,
    'ope_inspect_system': _tool_inspect_system,
    'ope_add_element': _tool_add_element,
    'ope_auto_focus': _tool_auto_focus,
    'ope_check_coherent_convergence': _tool_check_coherent_convergence,
    'ope_render_plots': _tool_render_plots,
    'ope_propagate_asr': _tool_propagate_asr,
    'ope_compensate_wavefront': _tool_compensate_wavefront,
    'ope_analyze_interferometry': _tool_analyze_interferometry,
}


def _call_tool(name: str, args: dict[str, Any], policy: WorkspacePolicy | None = None) -> dict[str, Any]:
    from .agent_tools import diagnose_cli_error

    pol = policy or WorkspacePolicy.from_config()
    ctx: dict[str, Any] = {'loaded_doc': None}
    try:
        validated = _validate_tool_args(name, args)
        return _TOOL_HANDLERS[name](validated, pol, ctx)
    except McpArgumentError as exc:
        return exc.to_payload()
    except WorkspaceBoundaryError as exc:
        return dict(
            _mcp_tool_error=True,
            code='PATH_OUTSIDE_WORKSPACE',
            message=str(exc),
            access=exc.access,
            allowed_roots=exc.allowed_roots,
            hint=f'Use a path inside the allowed workspace root(s): {exc.allowed_roots}.',
        )
    except Exception as exc:
        return dict(_mcp_tool_error=True, **diagnose_cli_error(exc, ctx['loaded_doc']))


def handle_rpc_message(
    msg: dict[str, Any],
    *,
    policy: WorkspacePolicy | None = None,
    workspace_roots: list[str | Path] | tuple[str | Path, ...] | None = None,
) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request or notification."""
    if not isinstance(msg, dict):
        return {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32600, 'message': 'Invalid Request: expected JSON object'}}
    method = msg.get('method', '')
    req_id = msg.get('id')
    raw_params = msg.get('params')

    if req_id is None:
        return None
    if raw_params is not None and not isinstance(raw_params, dict):
        return {'jsonrpc': '2.0', 'id': req_id, 'error': {'code': -32602, 'message': 'Invalid params: expected JSON object'}}
    params = raw_params or {}

    pol = policy or WorkspacePolicy.from_config(workspace_roots=workspace_roots)

    if method == 'initialize':
        proto = params.get('protocolVersion', '2024-11-05')
        ws_note = f' Active workspace write roots: {[str(r) for r in pol.write_roots]}.' if pol.enforced else ''
        return {
            'jsonrpc': '2.0',
            'id': req_id,
            'result': {
                'protocolVersion': proto,
                'capabilities': {'tools': {'listChanged': False}},
                'serverInfo': SERVER_INFO,
                'instructions': (
                    'Use ope_convert_zmx(direction="inspect_zmx"|"zmx_to_ope"|"zmx_to_nonseq"|"ope_to_zmx") for deterministic Zemax inspection & conversion (never hand-parse .zmx), '
                    'ope_source for illumination configuration, measured CSV import and diagnostics, ope_inspect_system for compact verification_tiers/quality summaries and artifact paths (read report.md or JSONs on demand), '
                    'ope_create_from_template for starter benches, ope_add_element (supports coatings/TMM, directional inline monitors, curved coherent gratings) + ope_auto_focus to build/align 3D systems without manual Euler math, '
                    'ope_patch_model for @ID edits/removals/additions (creates new files by default; force=false), ope_check_coherent_convergence for multi-reflection stability, '
                    'and ope_analyze_interferometry for pure post-processing sequential wavefront superposition, .npz archive export, zero-retrace route remix, and FTPSI cavity spectra.'
                    + ws_note
                ),
            },
        }
    if method == 'ping':
        return {'jsonrpc': '2.0', 'id': req_id, 'result': {}}
    if method == 'tools/list':
        return {'jsonrpc': '2.0', 'id': req_id, 'result': {'tools': TOOLS}}
    if method == 'tools/call':
        t_name = params.get('name', '')
        raw_args = params.get('arguments')
        t_args = {} if raw_args is None else raw_args
        out = _call_tool(t_name, t_args, policy=pol)
        is_err = bool(out.pop('_mcp_tool_error', False)) if isinstance(out, dict) else False
        compact_text = json.dumps(out, ensure_ascii=False, separators=(',', ':')) if isinstance(out, dict) else str(out)
        result_obj: dict[str, Any] = {
            'content': [{'type': 'text', 'text': compact_text}],
            'isError': is_err,
        }
        if isinstance(out, dict):
            result_obj['structuredContent'] = out
        return {
            'jsonrpc': '2.0',
            'id': req_id,
            'result': result_obj,
        }
    if method == 'resources/list':
        return {'jsonrpc': '2.0', 'id': req_id, 'result': {'resources': []}}
    if method == 'prompts/list':
        return {'jsonrpc': '2.0', 'id': req_id, 'result': {'prompts': []}}

    return {
        'jsonrpc': '2.0',
        'id': req_id,
        'error': {'code': -32601, 'message': f'Method not found: {method}'},
    }


def _read_exact(stream, n: int) -> bytes:
    """Read exactly n bytes from a binary stream unless EOF is reached first."""
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b''.join(chunks)


def _is_header_line(stripped: bytes) -> bool:
    if stripped.startswith((b'{', b'[')) or b':' not in stripped:
        return False
    key = stripped.split(b':', 1)[0].strip()
    return bool(key) and all(33 <= b <= 126 and b != ord(':') for b in key)


def _read_framed_body(first_line: bytes, stream) -> tuple[bytes | None, str | None]:
    """Read header-framed JSON-RPC payload supporting arbitrary header order (e.g. Content-Type before Content-Length)."""
    headers: dict[str, str] = {}
    cur = first_line
    while True:
        s = cur.strip()
        if not s:
            break
        if b':' in s:
            k, v = s.split(b':', 1)
            headers[k.strip().decode('ascii', errors='replace').lower()] = v.strip().decode('ascii', errors='replace')
        cur = stream.readline()
        if not cur or cur in (b'\r\n', b'\n'):
            break
    raw_len = headers.get('content-length')
    if raw_len is None:
        return None, 'Missing Content-Length header'
    try:
        length = int(raw_len)
    except ValueError:
        return None, f'Invalid Content-Length header: {raw_len!r}'
    if length < 0:
        return None, f'Negative Content-Length header: {length}'
    body = _read_exact(stream, length)
    if len(body) < length:
        return None, None
    return body, None


def serve_stdio(
    stdin=None,
    stdout=None,
    *,
    policy: WorkspacePolicy | None = None,
    workspace_roots: list[str | Path] | tuple[str | Path, ...] | None = None,
) -> int:
    """Run MCP STDIO loop supporting both newline-delimited JSON-RPC and Content-Length headers."""
    inp = (sys.stdin.buffer if stdin is None else stdin)
    out = (sys.stdout.buffer if stdout is None else stdout)
    pol = policy or WorkspacePolicy.from_config(workspace_roots=workspace_roots)

    while True:
        line = inp.readline()
        if not line:
            break
        stripped = line.strip()
        if not stripped:
            continue
        use_headers = _is_header_line(stripped)
        if use_headers:
            body, hdr_err = _read_framed_body(line, inp)
            if hdr_err is not None:
                resp = {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32700, 'message': f'Parse error: {hdr_err}'}}
                raw = json.dumps(resp, ensure_ascii=False).encode('utf-8')
                out.write(f'Content-Length: {len(raw)}\r\n\r\n'.encode('ascii') + raw)
                out.flush()
                continue
            if body is None:
                break
        else:
            body = stripped

        try:
            msg = json.loads(body.decode('utf-8'))
        except Exception as exc:
            resp = {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32700, 'message': f'Parse error: {exc}'}}
            raw = json.dumps(resp, ensure_ascii=False).encode('utf-8')
            out.write(f'Content-Length: {len(raw)}\r\n\r\n'.encode('ascii') + raw if use_headers else raw + b'\n')
            out.flush()
            continue

        resp = handle_rpc_message(msg, policy=pol)
        if resp is not None:
            raw = json.dumps(resp, ensure_ascii=False).encode('utf-8')
            if use_headers:
                out.write(f'Content-Length: {len(raw)}\r\n\r\n'.encode('ascii') + raw)
            else:
                out.write(raw + b'\n')
            out.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for STDIO MCP server with default CWD workspace confinement."""
    p = argparse.ArgumentParser(prog='ope-optics-mcp', description='Optical Path Explorer STDIO MCP Server')
    p.add_argument(
        '--workdir',
        action='append',
        default=None,
        help='Allowed workspace directory root for MCP file reads/writes (repeatable; defaults to OPE_MCP_WORKDIR or current working directory)',
    )
    p.add_argument(
        '--read-dir',
        action='append',
        default=None,
        help='Additional read-only directory allowed for reading models/glass catalogs (repeatable)',
    )
    a = p.parse_args(argv)
    pol = WorkspacePolicy.from_config(
        workspace_roots=a.workdir,
        default_cwd_if_unset=True,
        extra_read_roots=a.read_dir,
    )
    return serve_stdio(policy=pol)


if __name__ == '__main__':
    raise SystemExit(main())
