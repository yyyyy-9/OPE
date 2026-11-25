"""12-task end-to-end pure-simulation Pass@1 benchmark suite for small LLMs / AI agents.

Usage:
  # 1. Verify benchmark fixtures, CLI reference solutions, and physical graders (12/12):
  python -m ope_optics.agent_eval oracle

  # 2. Stage isolated task directories for any external agent harness, then grade:
  python -m ope_optics.agent_eval stage --workdir ./eval_run
  python -m ope_optics.agent_eval grade --workdir ./eval_run --model-name "flash-agent" --out report.json

  # 3. Benchmark any OpenAI-compatible endpoint (Ollama / vLLM / LM Studio / Cloud Flash):
  python -m ope_optics.agent_eval openai --api-base http://localhost:11434/v1 --model qwen2.5-coder:7b --out report.json
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable
import urllib.error
import urllib.request

import numpy as np


PNG_MAGIC = b'\x89PNG\r\n\x1a\n'


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8-sig'))


def _is_valid_png(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 64 and path.read_bytes()[:8] == PNG_MAGIC


# ---------------------------------------------------------------------------
# Staged Fixture Builders (100% deterministic, zero external files required)
# ---------------------------------------------------------------------------

def _stage_empty_bench(task_dir: Path, filename: str = 'empty_bench.ope.json') -> None:
    from .api import examples
    m = examples('folded_mirror', fmt='model')
    m['id'] = 'empty_bench'
    m['name'] = 'Empty Collimated Bench'
    m['mode'] = 'nonsequential'
    m['elements'] = []
    m['illumination'].update(width_mm=8.0, height_mm=8.0, samples_x=9, samples_y=9, lambda_nm=532.0, wavelengths_nm=[532.0], wavelength_weights=[1.0])
    _write_json(task_dir / filename, m)


def _stage_splitter_bench(task_dir: Path) -> None:
    from .api import examples
    m = examples('splitter', fmt='model')
    _write_json(task_dir / 'bs_bench.ope.json', m)


def _stage_cavity_model(task_dir: Path, filename: str, *, include_detector: bool, max_events: int = 12, rear_refl: float = 0.5) -> None:
    from .conventions import UNITS
    from .optical_model import normalize
    from .scene import CATALOG, DEFAULTS

    elems = []
    if include_detector:
        elems.append(dict(
            id='DET_RET',
            name='Return Detector',
            type='detector',
            enabled=True,
            position_mm=[0.0, 0.0, -5.0],
            rotation_deg=[0.0, 0.0, 0.0],
            parameters={**copy.deepcopy(DEFAULTS['detector']), 'width_mm': 8.0, 'height_mm': 8.0, 'pixels_x': 48, 'pixels_y': 48, 'absorb': True},
        ))
    elems.extend([
        dict(
            id='SLAB',
            name='N-BK7 Wedge Plate',
            type='plate',
            enabled=True,
            position_mm=[0.0, 0.0, 25.0],
            rotation_deg=[0.0, 0.0, 0.0],
            parameters=dict(diameter_mm=20.0, thickness_mm=5.0, medium_id='glass', absorb_edge=True, wedge_x_deg=0.003, wedge_y_deg=0.0),
        ),
        dict(
            id='M_REAR',
            name='Rear Cavity Mirror',
            type='mirror',
            enabled=True,
            position_mm=[0.0, 0.0, 40.0],
            rotation_deg=[0.0, 0.0, 0.0],
            parameters={**copy.deepcopy(DEFAULTS['mirror']), 'diameter_mm': 20.0, 'reflectance': float(rear_refl)},
        ),
    ])
    m = dict(
        schema='ope-optical-model-v1',
        id='fizeau_slab_cavity',
        name='Fizeau Slab Cavity',
        units=copy.deepcopy(UNITS),
        mode='nonsequential',
        environment=dict(medium_id='ambient'),
        media=dict(
            ambient=dict(name='Air', model='constant', index=1.0),
            glass=dict(name='N-BK7', model='constant', index=1.5168),
        ),
        illumination={
            **copy.deepcopy(CATALOG['source_defaults']),
            'shape': 'rectangle',
            'width_mm': 3.0,
            'height_mm': 3.0,
            'samples_x': 7,
            'samples_y': 7,
            'lambda_nm': 632.8,
            'wavelengths_nm': [632.8],
            'wavelength_weights': [1.0],
        },
        elements=elems,
        tracing={
            **copy.deepcopy(CATALOG['trace_defaults']),
            'fresnel_split': True,
            'max_events': int(max_events),
            'max_paths': 80000,
            'min_relative_weight': 1e-6,
        },
        analysis=dict(detector_id='DET_RET' if include_detector else ''),
        metadata=dict(purpose='Small-LLM cavity benchmark fixture'),
    )
    _write_json(task_dir / filename, normalize(m) if include_detector else m)


def _stage_two_cfg_fizeau_zmx(task_dir: Path, filename: str = 'fizeau_2cfg.zmx') -> None:
    """2-config Fizeau interferometer .zmx (4mm n=1.5 glass + 5mm air -> exact 2*(4*1.5+5) = 22.0 mm OPL < 25.2 mm Nyquist)."""
    lines = [
        'VERS 250606 315 20120530 20120530',
        'MODE SEQ',
        'NAME Two_Config_Fizeau_Cavity',
        'UNIT MM X W X CM MR CPMM LU',
        'ENPD 10',
        'ENVD 20 1 0',
        'FTYP 0 0 1 1 0 0 0 1',
        'RAIM 0 0 2 0 0 1 0 0',
        'ROPD 2',
        'PWAV 1',
        'WAVM 1 0.6328 1',
        'XFLN 0',
        'YFLN 0',
        'FWGN 1',
        'GLRS 1 0',
        'SURF 0',
        '  COMM OBJECT',
        '  TYPE STANDARD',
        '  CURV 0 0 0 0 0 ""',
        '  DISZ INFINITY',
        '  DIAM 0 0 0 0 1 ""',
        'SURF 1',
        '  COMM STOP',
        '  STOP',
        '  TYPE STANDARD',
        '  CURV 0 0 0 0 0 ""',
        '  DISZ 15',
        '  DIAM 6 1 0 0 1 ""',
        '  CLAP 0 6 0 0',
        'SURF 2',
        '  COMM L1_F',
        '  TYPE STANDARD',
        '  CURV 0 0 0 0 0 ""',
        '  DISZ 5',
        '  GLAS ___BLANK 1 0 1.5 0 0 0 0 0 0',
        '  DIAM 10 1 0 0 1 ""',
        '  CLAP 0 10 0 0',
        'SURF 3',
        '  COMM L1_B',
        '  TYPE STANDARD',
        '  CURV 0 0 0 0 0 ""',
        '  DISZ 20',
        '  DIAM 10 1 0 0 1 ""',
        '  CLAP 0 10 0 0',
        'SURF 4',
        '  COMM CAV_F_MIR',
        '  TYPE STANDARD',
        '  CURV 0 0 0 0 0 ""',
        '  HIDE 0 0 0 0 0 0 0 0 0 0 0 0 0',
        '  DISZ -10',
        '  GLAS MIRROR',
        '  DIAM 10 1 0 0 1 ""',
        '  CLAP 0 10 0 0',
        'SURF 5',
        '  COMM CAV_F_TRANS',
        '  TYPE STANDARD',
        '  CURV 0 0 0 0 0 ""',
        '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0',
        '  DISZ 4',
        '  GLAS ___BLANK 1 0 1.5 0 0 0 0 0 0',
        '  DIAM 10 1 0 0 1 ""',
        '  CLAP 0 10 0 0',
        '  COAT I.95',
        'SURF 6',
        '  COMM CAV_B_TRANS',
        '  TYPE STANDARD',
        '  CURV 0 0 0 0 0 ""',
        '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0',
        '  DISZ 5',
        '  DIAM 10 1 0 0 1 ""',
        '  CLAP 0 10 0 0',
        '  COAT I.99999999',
        'SURF 7',
        '  COMM TEST_MIR',
        '  TYPE STANDARD',
        '  CURV 0 0 0 0 0 ""',
        '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0',
        '  DISZ -5',
        '  GLAS MIRROR',
        '  DIAM 10 1 0 0 1 ""',
        '  CLAP 0 10 0 0',
        'SURF 8',
        '  COMM CAV_B_RET',
        '  TYPE STANDARD',
        '  CURV 0 0 0 0 0 ""',
        '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0',
        '  DISZ -4',
        '  GLAS ___BLANK 1 0 1.5 0 0 0 0 0 0',
        '  DIAM 10 1 0 0 1 ""',
        '  CLAP 0 10 0 0',
        '  COAT I.99999999',
        'SURF 9',
        '  COMM CAV_F_RET',
        '  TYPE STANDARD',
        '  CURV 0 0 0 0 0 ""',
        '  HIDE 0 0 0 0 0 1 0 0 0 0 0 0 0',
        '  DISZ -10',
        '  DIAM 10 1 0 0 1 ""',
        '  CLAP 0 10 0 0',
        '  COAT I.95',
        'SURF 10',
        '  COMM OBS_PLANE',
        '  TYPE STANDARD',
        '  CURV 0 0 0 0 0 ""',
        '  DISZ 0',
        '  DIAM 12 1 0 0 1 ""',
        '  CLAP 0 12 0 0',
        'MNUM 2 1',
        'IGNR 4 1 0 0 0 0 0 1 1 1 0 0 "" 0',
        'IGNR 4 2 1 0 0 0 0 1 1 1 0 0 "" 0',
        'IGNR 5 1 1 0 0 0 0 1 1 1 0 0 "" 0',
        'IGNR 5 2 0 0 0 0 0 1 1 1 0 0 "" 0',
        'IGNR 6 1 1 0 0 0 0 1 1 1 0 0 "" 0',
        'IGNR 6 2 0 0 0 0 0 1 1 1 0 0 "" 0',
        'IGNR 7 1 1 0 0 0 0 1 1 1 0 0 "" 0',
        'IGNR 7 2 0 0 0 0 0 1 1 1 0 0 "" 0',
        'IGNR 8 1 1 0 0 0 0 1 1 1 0 0 "" 0',
        'IGNR 8 2 0 0 0 0 0 1 1 1 0 0 "" 0',
        'IGNR 9 1 1 0 0 0 0 1 1 1 0 0 "" 0',
        'IGNR 9 2 0 0 0 0 0 1 1 1 0 0 "" 0',
    ]
    (task_dir / filename).write_bytes(('\ufeff' + '\r\n'.join(lines) + '\r\n').encode('utf-16-le'))


def _stage_diam_zero_zmx(task_dir: Path, filename: str = 'collimator_diam0.zmx') -> None:
    """Zemax-19 style prescription with DIAM = 0 automatic semi-diameters and zero COMM lines."""
    zmx = """VERS 190513 80 12345
MODE SEQ
NAME Zemax19_DiamZero_Bench
UNIT MM X W X CM MR CPMM
ENPD 20.0
ENVD 20.0 1.0 0
GFAC 0 0
FTYP 0 0 2 1 0 0 0
XFLN 0.0 0.5
YFLN 0.0 0.0
FWGN 1.0 1.0
WAVM 1 0.6328 1.0
PWAV 1
GLRS 1 0
SURF 0
  TYPE STANDARD
  CURV 0.0
  DISZ INFINITY
  DIAM 0.0 0 0 0 ""
SURF 1
  STOP
  TYPE STANDARD
  CURV 0.0
  DISZ 20.0
  DIAM 10.0 1 0 0 ""
SURF 2
  TYPE STANDARD
  CURV 0.005
  DISZ 5.0
  GLAS N-BK7 0 0 1.5168 64.17 0 0 0 0 0 0
  DIAM 0 0 0 0 ""
  FLAP
SURF 3
  TYPE STANDARD
  CURV -0.005
  DISZ 40.0
  DIAM 0 0 0 0 ""
  FLAP
SURF 4
  TYPE STANDARD
  CURV 0.0
  DISZ 0.0
  DIAM 0 0 0 0 ""
"""
    (task_dir / filename).write_text(zmx, encoding='utf-8')


def _stage_tilted_focus(task_dir: Path) -> None:
    from .api import examples
    m = examples('focusing_tilted_sensor', fmt='model')
    _write_json(task_dir / 'tilted_focus.ope.json', m)


_TWO_BEAM_FALLBACK: dict[str, Any] = {
    'schema': 'ope-optical-model-v1',
    'id': 'tilted-mirror-interferometer',
    'name': '两束剪切干涉 · 倾斜平面镜',
    'units': {'length': 'mm', 'wavelength': 'nm', 'spectral_width': 'pm', 'angle': 'deg', 'opd': 'nm'},
    'mode': 'nonsequential',
    'environment': {'medium_id': 'ambient'},
    'media': {'ambient': {'name': '环境介质', 'model': 'constant', 'index': 1}},
    'illumination': {
        'position': [0, 0, 0], 'rotation': [0, 0, 0], 'kind': 'finite', 'shape': 'rectangle',
        'width_mm': 2, 'height_mm': 2, 'divergence_x_mrad': 0, 'divergence_y_mrad': 0,
        'samples_x': 9, 'samples_y': 9, 'lambda_nm': 633, 'span_pm': 0, 'wavelength_count': 1, 'spectrum_fwhm_pm': 100,
        'fields': [{'id': 'field_0', 'offset_mm': [0, 0, 0], 'tilt_deg': [0, 0.01], 'weight': 1}],
    },
    'elements': [
        {
            'id': 'BS', 'name': '分光面', 'type': 'splitter', 'enabled': True,
            'position_mm': [0, 0, 5], 'rotation_deg': [0, 0, 0],
            'parameters': {'width_mm': 30, 'height_mm': 30, 'reflectance': 0.5, 'transmittance': 0.5, 'reflection_phase_rad': 1.5707963267948966, 'transmission_phase_rad': 0},
        },
        {
            'id': 'M', 'name': '反射镜', 'type': 'mirror', 'enabled': True,
            'position_mm': [0, 0, 520], 'rotation_deg': [0, 0.03, 0],
            'parameters': {'shape': 'circle', 'diameter_mm': 25, 'width_mm': 25, 'height_mm': 25, 'radius_mm': 0, 'conic': 0, 'a4': 0, 'a6': 0, 'a8': 0, 'a10': 0, 'profile': 'sphere', 'reflectance': 1, 'reflection_phase_rad': 3.141592653589793},
        },
        {
            'id': 'CCD', 'name': '探测器', 'type': 'detector', 'enabled': True,
            'position_mm': [0, 0, -1], 'rotation_deg': [0, 0, 0],
            'parameters': {'width_mm': 4, 'height_mm': 2, 'pixels_x': 80, 'pixels_y': 10, 'absorb': True, 'shape': 'rectangle'},
        },
    ],
    'tracing': {'max_events': 4, 'max_distance_mm': 2000, 'min_relative_weight': 1e-12, 'max_paths': 60000, 'fresnel_split': True},
    'analysis': {
        'detector_id': 'CCD', 'scan_span_pm': 10, 'scan_samples': 161, 'scan_samples_x': 9, 'scan_samples_y': 5, 'instrument_fwhm_pm': 1,
        'trace_options': {'spatial_coherence': 'coherent', 'jones_uv': [[0, 0], [1, 0]]},
    },
    'metadata': {
        'description': '633 nm 均匀单模准直光经过分光面；相机接收直接反射和经倾斜镜一次往返的两条路径。',
        'camera_measurement': '相机像元积分功率，以入射总功率为 1。',
        'truncation': 'max_events=4 selects the direct reflection and first mirror return; later cavity returns are excluded.',
    },
}


def _stage_two_beam(task_dir: Path) -> None:
    rel = Path('python_backend') / 'examples' / 'tilted_mirror_interferometer.ope.json'
    candidates = [Path(p) / rel for p in (Path(__file__).resolve().parents[3] if len(Path(__file__).resolve().parents) > 3 else Path('.'), os.environ.get('OPE_APP_ROOT') or '.', Path.cwd())]
    src = next((c for c in candidates if c.is_file()), None)
    doc = _read_json(src) if src is not None else copy.deepcopy(_TWO_BEAM_FALLBACK)
    _write_json(task_dir / 'two_beam.ope.json', doc)


def _stage_broken_bench(task_dir: Path) -> None:
    from .agent_builder import add_element
    from .api import examples

    base = examples('folded_mirror', fmt='model')
    base['mode'] = 'nonsequential'
    base['elements'] = []
    base['illumination'].update(width_mm=6.0, height_mm=6.0, samples_x=9, samples_y=9)
    r1 = add_element(base, elem_type='mirror', elem_id='M1', after='SOURCE', spacing_mm=50.0, tilt_deg=[0.0, -45.0, 0.0], diameter_mm=30.0)
    r2 = add_element(r1['model'], elem_type='lens', elem_id='L1', after='M1', spacing_mm=30.0, focal_mm=50.0, material='N-BK7', coating='ideal_ar', diameter_mm=25.0)
    r3 = add_element(r2['model'], elem_type='detector', elem_id='CCD', after='L1', spacing_mm=50.0, diameter_mm=15.0)
    broken = copy.deepcopy(r3['model'])
    # Misplace CCD onto the unreflected +Z axis so 0 rays reach it!
    broken['elements'][-1]['position_mm'] = [0.0, 0.0, 140.0]
    broken['elements'][-1]['rotation_deg'] = [0.0, 0.0, 0.0]
    _write_json(task_dir / 'broken_bench.ope.json', broken)


# ---------------------------------------------------------------------------
# Task Specification & Physical Oracle Definitions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EvalTask:
    id: str
    category: str
    title: str
    prompt: str
    stage_fn: Callable[[Path], None]
    oracle_cmds: Callable[[Path], list[list[str]]]
    grade_fn: Callable[[Path], tuple[bool, dict[str, Any]]]


def _grade_t01(d: Path) -> tuple[bool, dict[str, Any]]:
    kep = d / 'kep.ope.json'
    rep = d / 'run_kep' / 'report.md'
    png = d / 'run_kep' / 'dashboard.png'
    tr_p = d / 'run_kep' / 'trace.json'
    if not (kep.is_file() and rep.is_file() and _is_valid_png(png) and tr_p.is_file()):
        return False, {'reason': 'Missing kep.ope.json or run_kep/{report.md,dashboard.png,trace.json}'}
    m = _read_json(kep)
    tr = _read_json(tr_p)
    dets = {x['id']: x['count'] for x in tr.get('detectors', [])}
    ok = m.get('schema') == 'ope-optical-model-v1' and dets.get('CCD_OUT', 0) > 20
    return ok, {'schema': m.get('schema'), 'ccd_out_hits': dets.get('CCD_OUT', 0)}


def _grade_t02(d: Path) -> tuple[bool, dict[str, Any]]:
    foc = d / 'focused.ope.json'
    if not foc.is_file():
        return False, {'reason': 'Missing focused.ope.json'}
    from .propagation import trace_model
    from .optical_model import normalize
    m = normalize(_read_json(foc))
    ids = {e['id']: e for e in m.get('elements', [])}
    if not {'M1', 'L1', 'CCD'}.issubset(ids):
        return False, {'reason': f'Expected elements M1, L1, CCD; found {list(ids)}'}
    tr = trace_model(m, detail='summary')
    ccd = next((x for x in tr.get('detectors', []) if x['id'] == 'CCD'), {})
    hits = int(ccd.get('count', 0))
    rms = float(ccd.get('rms_radius_mm') or 999.0)
    pos = ids['CCD']['position_mm']
    ok = hits >= 40 and rms < 0.08 and pos[0] > 80.0 and abs(pos[2] - 40.0) < 2.0
    return ok, {'ccd_hits': hits, 'spot_rms_mm': round(rms, 6), 'ccd_position_mm': [round(v, 3) for v in pos]}


def _grade_t03(d: Path) -> tuple[bool, dict[str, Any]]:
    p_m = d / 'bs_35_65.ope.json'
    p_tr = d / 'bs_out' / 'result.json'
    if not p_tr.is_file() and (d / 'bs_out.json').is_file():
        p_tr = d / 'bs_out.json'
    if not (p_m.is_file() and p_tr.is_file()):
        return False, {'reason': 'Missing bs_35_65.ope.json or bs_out/result.json'}
    tr = _read_json(p_tr)
    dets = {x['id']: float(x['weight']) for x in tr.get('detectors', [])}
    launched = float((tr.get('budget') or {}).get('launched', 1.0))
    r_frac = dets.get('CCD_R', 0.0) / max(launched, 1e-12)
    t_frac = dets.get('CCD_T', 0.0) / max(launched, 1e-12)
    ok = abs(r_frac - 0.35) < 1e-4 and abs(t_frac - 0.65) < 1e-4
    return ok, {'r_fraction': round(r_frac, 6), 't_fraction': round(t_frac, 6)}


def _grade_t04(d: Path) -> tuple[bool, dict[str, Any]]:
    p_m = d / 'cavity_mon.ope.json'
    p_tr = d / 'cav_trace.json'
    if not (p_m.is_file() and p_tr.is_file()):
        return False, {'reason': 'Missing cavity_mon.ope.json or cav_trace.json'}
    m = _read_json(p_m)
    mon = next((e for e in m.get('elements', []) if e.get('id') == 'MON_RET'), None)
    if not mon:
        return False, {'reason': 'Element MON_RET not found in cavity_mon.ope.json'}
    params = mon.get('parameters', {})
    tr = _read_json(p_tr)
    det_mon = next((x for x in tr.get('detectors', []) if x['id'] == 'MON_RET'), {})
    w = float(det_mon.get('weight', 0.0))
    launched = float((tr.get('budget') or {}).get('launched', 1.0))
    # Backward-only inline monitor sees reflected cavity return (>0.4*launched, <0.95*launched), NOT 100% forward beam!
    ok = (
        params.get('absorb') is False
        and params.get('direction_filter') == 'backward'
        and 0.15 * launched < w < 0.95 * launched
    )
    return ok, {'absorb': params.get('absorb'), 'direction_filter': params.get('direction_filter'), 'return_fraction': round(w / max(launched, 1e-12), 5)}


def _grade_t05(d: Path) -> tuple[bool, dict[str, Any]]:
    info_p = d / 'zmx_info.json'
    c1 = d / 'split_zmx' / 'fizeau_2cfg_cfg1.zmx'
    c2 = d / 'split_zmx' / 'fizeau_2cfg_cfg2.zmx'
    if not (info_p.is_file() and c1.is_file() and c2.is_file()):
        return False, {'reason': 'Missing zmx_info.json or split_zmx/fizeau_2cfg_cfg{1,2}.zmx'}
    from .zemax_file import inspect_zmx_summary
    raw_info = _read_json(info_p)
    info = raw_info.get('data', raw_info)
    s1 = inspect_zmx_summary(c1)
    s2 = inspect_zmx_summary(c2)
    ig1 = s1['per_config'][0]['ignored_rows']
    ig2 = s2['per_config'][0]['ignored_rows']
    ok = info.get('total_configs') == 2 and ig1 == 0 and ig2 == 0
    return ok, {'total_configs': info.get('total_configs'), 'cfg1_ignored': ig1, 'cfg2_ignored': ig2}


def _grade_t06(d: Path) -> tuple[bool, dict[str, Any]]:
    ope_p = d / 'collimator.ope.json'
    aud_p = d / 'audit.md'
    if not (ope_p.is_file() and aud_p.is_file()):
        return False, {'reason': 'Missing collimator.ope.json or audit.md'}
    m = _read_json(ope_p)
    if m.get('schema') == 'ope-optical-project-v1':
        m = m['models'][0]
    widths = [
        float((e.get('parameters', {}).get('aperture') or e.get('parameters', {})).get('width_mm', 0.0))
        for e in m.get('elements', [])
    ]
    aud = (m.get('metadata') or {}).get('geometry_audit') or {}
    ok = min(widths or [0.0]) > 15.0 and aud.get('status') == 'passed' and len(aud_p.read_text(encoding='utf-8')) > 80
    return ok, {'min_element_width_mm': round(min(widths or [0.0]), 4), 'audit_status': aud.get('status')}


def _grade_t07(d: Path) -> tuple[bool, dict[str, Any]]:
    ns_p = d / 'fizeau_ns.ope.json'
    if not ns_p.is_file():
        return False, {'reason': 'Missing fizeau_ns.ope.json'}
    m = _read_json(ns_p)
    md = (m.get('metadata') or {}).get('merge_diagnostics') or {}
    aud = (m.get('metadata') or {}).get('geometry_audit') or {}
    ok = (
        m.get('mode') == 'nonsequential'
        and md.get('detector_placement') == 'cavity_inline'
        and len(md.get('ar_upstream_surfaces', [])) >= 2
        and aud.get('status') == 'passed'
    )
    return ok, {'mode': m.get('mode'), 'detector_placement': md.get('detector_placement'), 'ar_upstream_count': len(md.get('ar_upstream_surfaces', [])), 'audit_status': aud.get('status')}


def _grade_t08(d: Path) -> tuple[bool, dict[str, Any]]:
    res_p = d / 'tilted_out' / 'result.json'
    if not res_p.is_file() and (d / 'tilted_out' / 'trace.json').is_file():
        res_p = d / 'tilted_out' / 'trace.json'
    pngs = list((d / 'tilted_out').glob('*.png')) if (d / 'tilted_out').is_dir() else []
    if not (res_p.is_file() and any(_is_valid_png(p) for p in pngs)):
        return False, {'reason': 'Missing tilted_out/result.json (or trace.json) or valid PNG plot'}
    res = _read_json(res_p)
    intf = res.get('interference', [])
    ok = len(intf) >= 1 and float(intf[0].get('coherent_total_power', 0.0)) > 0.1
    return ok, {'interference_rows': len(intf), 'png_count': len(pngs)}


def _grade_t09(d: Path) -> tuple[bool, dict[str, Any]]:
    cj = d / 'conv.json'
    cm = d / 'conv.md'
    if not (cj.is_file() and cm.is_file()):
        return False, {'reason': 'Missing conv.json or conv.md'}
    raw = _read_json(cj)
    conv = raw.get('data', raw)
    steps = [int(s['max_events']) for s in conv.get('steps', [])]
    ok = conv.get('schema') == 'ope-coherent-convergence-v1' and steps == [6, 10, 14] and 'Convergence' in cm.read_text(encoding='utf-8')
    return ok, {'schema': conv.get('schema'), 'steps': steps, 'converged': conv.get('converged')}


def _grade_t10(d: Path) -> tuple[bool, dict[str, Any]]:
    npz_p = d / 'fields.npz'
    rem_p = d / 'remix.json'
    png_p = d / 'fringes.png'
    if not (npz_p.is_file() and rem_p.is_file() and _is_valid_png(png_p)):
        return False, {'reason': 'Missing fields.npz, remix.json, or valid fringes.png'}
    from .interferometry import load_interference_npz
    arch = load_interference_npz(npz_p)
    raw = _read_json(rem_p)
    rem = raw.get('data', raw)
    w0 = (rem.get('wavelength_analyses') or [{}])[0]
    vis = float(w0.get('michelson_visibility') or w0.get('fringe_visibility') or 0.0)
    ok = arch['metadata'].get('quadrature_mode') == 'exact_gauss_3x3' and vis > 0.5
    return ok, {'quadrature_mode': arch['metadata'].get('quadrature_mode'), 'michelson_visibility': round(vis, 5)}


def _grade_t11(d: Path) -> tuple[bool, dict[str, Any]]:
    ft_p = d / 'ftpsi.json'
    png_p = d / 'ftpsi.png'
    if not (ft_p.is_file() and _is_valid_png(png_p)):
        return False, {'reason': 'Missing ftpsi.json or valid ftpsi.png'}
    raw = _read_json(ft_p)
    ft = raw.get('data', raw)
    peaks = ft.get('top_peaks', [])
    top_opl = float(peaks[0]['opl_mm']) if peaks else 0.0
    # 2 * (4.0 * 1.5 + 5.0 * 1.0) = 22.00 mm
    ok = ft.get('schema') == 'ope-interferometry-ftpsi-v1' and abs(top_opl - 22.0) < 1.0
    return ok, {'schema': ft.get('schema'), 'top_opl_mm': round(top_opl, 4)}


def _grade_t12(d: Path) -> tuple[bool, dict[str, Any]]:
    fb = d / 'fixed_bench.ope.json'
    ft = d / 'fixed_trace.json'
    fs = d / 'fixed_summary.md'
    if not (fb.is_file() and ft.is_file() and fs.is_file()):
        return False, {'reason': 'Missing fixed_bench.ope.json, fixed_trace.json, or fixed_summary.md'}
    tr = _read_json(ft)
    raw_tr = tr.get('data', tr)
    launched = float((raw_tr.get('budget') or {}).get('launched', 1.0))
    ccd = next((x for x in raw_tr.get('detectors', []) if x['id'] == 'CCD'), {})
    det_frac = float(ccd.get('weight', 0.0)) / max(launched, 1e-12)
    md = fs.read_text(encoding='utf-8')
    ok = det_frac > 0.90 and 'Postprocess' in md
    return ok, {'detected_fraction': round(det_frac, 5), 'ccd_hits': ccd.get('count', 0)}


def build_eval_tasks() -> list[EvalTask]:
    return [
        EvalTask(
            id='T01_template_and_inspect',
            category='inspect_and_templates',
            title='Export Keplerian expander template and run one-shot field_trace inspection',
            prompt=(
                'Export the built-in `keplerian_expander` model template (`--format model`) to `kep.ope.json`, '
                'then run a one-shot `inspect` on `kep.ope.json` with `--coherence field_trace` saving all outputs into directory `run_kep`.'
            ),
            stage_fn=lambda d: None,
            oracle_cmds=lambda d: [
                ['examples', 'keplerian_expander', '--format', 'model', '--out', str(d / 'kep.ope.json'), '--force'],
                ['inspect', str(d / 'kep.ope.json'), '--coherence', 'field_trace', '--out-dir', str(d / 'run_kep'), '--force'],
            ],
            grade_fn=_grade_t01,
        ),
        EvalTask(
            id='T02_folded_bench_autofocus',
            category='semantic_assembly',
            title='Build 90-deg 3D folded focusing bench semantically and auto-focus CCD',
            prompt=(
                'Starting from `empty_bench.ope.json` in the current directory, semantically build a 3D folded focusing bench: '
                '(1) add mirror `M1` `40 mm` after `SOURCE` with `--tilt-deg 0,-45,0`; '
                '(2) add lens `L1` `35 mm` after `M1` with `--focal-mm 60`, `--material N-BK7`, and `--coating ideal_ar`; '
                '(3) add detector `CCD` (`--diameter-mm 12`) `30 mm` after `L1`; '
                '(4) run `auto-focus` on detector `CCD` and save the final focused model to `focused.ope.json`.'
            ),
            stage_fn=_stage_empty_bench,
            oracle_cmds=lambda d: [
                ['add-element', str(d / 'empty_bench.ope.json'), '--type', 'mirror', '--id', 'M1', '--after', 'SOURCE', '--spacing-mm', '40', '--tilt-deg', '0,-45,0', '--out', str(d / '_s1.json'), '--force'],
                ['add-element', str(d / '_s1.json'), '--type', 'lens', '--id', 'L1', '--after', 'M1', '--spacing-mm', '35', '--focal-mm', '60', '--material', 'N-BK7', '--coating', 'ideal_ar', '--out', str(d / '_s2.json'), '--force'],
                ['add-element', str(d / '_s2.json'), '--type', 'detector', '--id', 'CCD', '--after', 'L1', '--spacing-mm', '30', '--diameter-mm', '12', '--out', str(d / '_s3.json'), '--force'],
                ['auto-focus', str(d / '_s3.json'), '--detector', 'CCD', '--out', str(d / 'focused.ope.json'), '--force'],
            ],
            grade_fn=_grade_t02,
        ),
        EvalTask(
            id='T03_splitter_energy_budget',
            category='patch_and_trace',
            title='Patch beamsplitter R/T ratio by @ID and verify 35/65 branch energy split',
            prompt=(
                'Edit `bs_bench.ope.json` on a copy saved to `bs_35_65.ope.json` by setting element `@BS` parameters '
                '`reflectance=0.35` and `transmittance=0.65`, then run `trace` on `bs_35_65.ope.json` (`--detail hits`) into output directory `bs_out`.'
            ),
            stage_fn=_stage_splitter_bench,
            oracle_cmds=lambda d: [
                ['patch', str(d / 'bs_bench.ope.json'), '--set', '/elements/@BS/parameters/reflectance=0.35', '--set', '/elements/@BS/parameters/transmittance=0.65', '--out', str(d / 'bs_35_65.ope.json'), '--force'],
                ['trace', str(d / 'bs_35_65.ope.json'), '--detail', 'hits', '--out-dir', str(d / 'bs_out'), '--force'],
            ],
            grade_fn=_grade_t03,
        ),
        EvalTask(
            id='T04_inline_backward_monitor',
            category='directional_monitor',
            title='Insert lossless backward-only inline cavity monitor and trace return power',
            prompt=(
                'Add a non-absorbing inline detector `MON_RET` (`--inline --direction-filter backward`, `--diameter-mm 12`) '
                '`8 mm` downstream of `SOURCE` in `cavity_no_mon.ope.json`, save the updated model to `cavity_mon.ope.json`, '
                'and run `trace` on `cavity_mon.ope.json` saving the trace JSON directly to `cav_trace.json`.'
            ),
            stage_fn=lambda d: _stage_cavity_model(d, 'cavity_no_mon.ope.json', include_detector=False, max_events=12, rear_refl=0.5),
            oracle_cmds=lambda d: [
                ['add-element', str(d / 'cavity_no_mon.ope.json'), '--type', 'detector', '--id', 'MON_RET', '--after', 'SOURCE', '--spacing-mm', '8', '--diameter-mm', '12', '--inline', '--direction-filter', 'backward', '--out', str(d / 'cavity_mon.ope.json'), '--force'],
                ['trace', str(d / 'cavity_mon.ope.json'), '--out', str(d / 'cav_trace.json'), '--force'],
            ],
            grade_fn=_grade_t04,
        ),
        EvalTask(
            id='T05_zmx_inspect_and_split',
            category='zmx_exchange',
            title='Inspect 2-config Fizeau .zmx and split into clean single-config .zmx files',
            prompt=(
                'Inspect the multi-configuration Zemax file `fizeau_2cfg.zmx` saving the inspection JSON to `zmx_info.json`, '
                'and split all configurations into clean single-config `.zmx` files (with ignored surfaces stripped) inside directory `split_zmx`.'
            ),
            stage_fn=_stage_two_cfg_fizeau_zmx,
            oracle_cmds=lambda d: [
                ['exchange', 'inspect-zmx', str(d / 'fizeau_2cfg.zmx'), '--out', str(d / 'zmx_info.json'), '--force'],
                ['exchange', 'split-configs', str(d / 'fizeau_2cfg.zmx'), '--out-dir', str(d / 'split_zmx'), '--force'],
            ],
            grade_fn=_grade_t05,
        ),
        EvalTask(
            id='T06_zmx_diam_zero_import',
            category='zmx_exchange',
            title='Import Zemax-19 DIAM=0 prescription with automatic envelope healing and audit',
            prompt=(
                'Convert Configuration 1 of `collimator_diam0.zmx` (which contains `DIAM = 0` automatic semi-diameter surfaces) '
                'to `collimator.ope.json` using `--engine text`, then run geometry `audit` on `collimator.ope.json` saving a Markdown report to `audit.md`.'
            ),
            stage_fn=_stage_diam_zero_zmx,
            oracle_cmds=lambda d: [
                ['exchange', 'zmx-to-ope', str(d / 'collimator_diam0.zmx'), '--config', '1', '--engine', 'text', '--out', str(d / 'collimator.ope.json'), '--force'],
                ['audit', str(d / 'collimator.ope.json'), '--format', 'markdown', '--out', str(d / 'audit.md'), '--force'],
            ],
            grade_fn=_grade_t06,
        ),
        EvalTask(
            id='T07_zmx_to_nonseq_cavity',
            category='zmx_exchange',
            title='Merge 2-config Fizeau .zmx into physical non-sequential model with inline monitor and AR upstream',
            prompt=(
                'Merge the 2-configuration Zemax file `fizeau_2cfg.zmx` (`--engine text`) into a single physical non-sequential OPE model `fizeau_ns.ope.json` '
                'with `--detector-placement cavity_inline` and `--ar-upstream` enabled.'
            ),
            stage_fn=_stage_two_cfg_fizeau_zmx,
            oracle_cmds=lambda d: [
                ['exchange', 'zmx-to-nonseq', str(d / 'fizeau_2cfg.zmx'), '--engine', 'text', '--detector-placement', 'cavity_inline', '--ar-upstream', '--out', str(d / 'fizeau_ns.ope.json'), '--force'],
            ],
            grade_fn=_grade_t07,
        ),
        EvalTask(
            id='T08_tilted_sensor_field_trace',
            category='wave_and_field_tracing',
            title='Run unified field tracing with ASR diffraction onto 35-deg tilted focal sensor',
            prompt=(
                'Run `trace` on `tilted_focus.ope.json` (which focuses onto a 35-deg tilted sensor through a focal caustic) '
                'using `--coherence field_trace` and `--plot`, saving all outputs and PNG plots into directory `tilted_out`.'
            ),
            stage_fn=_stage_tilted_focus,
            oracle_cmds=lambda d: [
                ['trace', str(d / 'tilted_focus.ope.json'), '--coherence', 'field_trace', '--plot', '--out-dir', str(d / 'tilted_out'), '--force'],
            ],
            grade_fn=_grade_t08,
        ),
        EvalTask(
            id='T09_coherent_convergence_sweep',
            category='interferometry_and_coherence',
            title='Audit multi-reflection coherent path-truncation convergence across max_events=6,10,14',
            prompt=(
                'Run coherent path-truncation `convergence` checks on `slab_cavity.ope.json` across `--events 6,10,14`, '
                'saving the JSON result to `conv.json` and the Markdown report to `conv.md`.'
            ),
            stage_fn=lambda d: _stage_cavity_model(d, 'slab_cavity.ope.json', include_detector=True, max_events=6, rear_refl=0.9),
            oracle_cmds=lambda d: [
                ['convergence', str(d / 'slab_cavity.ope.json'), '--events', '6,10,14', '--out', str(d / 'conv.json'), '--force'],
                ['convergence', str(d / 'slab_cavity.ope.json'), '--events', '6,10,14', '--format', 'markdown', '--out', str(d / 'conv.md'), '--force'],
            ],
            grade_fn=_grade_t09,
        ),
        EvalTask(
            id='T10_npz_export_and_remix',
            category='interferometry_and_coherence',
            title='Export exact 3x3 Gauss .npz complex-field archive and zero-retrace remix routes 0,1',
            prompt=(
                'From `two_beam.ope.json`, export a binary complex-field archive `fields.npz` (via `interferometry --mode export_npz`), '
                'then run zero-retrace `interferometry --mode remix_routes` on `fields.npz` keeping routes `0,1` (`--include-routes 0,1`) '
                'saving summary JSON to `remix.json` and fringe plot to `fringes.png`.'
            ),
            stage_fn=_stage_two_beam,
            oracle_cmds=lambda d: [
                ['interferometry', str(d / 'two_beam.ope.json'), '--mode', 'export_npz', '--out', str(d / 'fields.npz'), '--force'],
                ['interferometry', str(d / 'fields.npz'), '--mode', 'remix_routes', '--include-routes', '0,1', '--out', str(d / 'remix.json'), '--out-plot', str(d / 'fringes.png'), '--force'],
            ],
            grade_fn=_grade_t10,
        ),
        EvalTask(
            id='T11_ftpsi_cavity_spectrum',
            category='interferometry_and_coherence',
            title='Demodulate 2-config Fizeau cavity optical path difference (22.0mm) via FTPSI spectrum',
            prompt=(
                'Run `interferometry` in `--mode ftpsi_spectrum` across configurations `1,2` (`--configs 1,2 --engine text`) '
                'on the 2-configuration Zemax file `fizeau_2cfg.zmx`, saving the FTPSI spectrum JSON to `ftpsi.json` and the spectrum plot PNG to `ftpsi.png`.'
            ),
            stage_fn=_stage_two_cfg_fizeau_zmx,
            oracle_cmds=lambda d: [
                ['interferometry', str(d / 'fizeau_2cfg.zmx'), '--mode', 'ftpsi_spectrum', '--configs', '1,2', '--engine', 'text', '--out', str(d / 'ftpsi.json'), '--out-plot', str(d / 'ftpsi.png'), '--force'],
            ],
            grade_fn=_grade_t11,
        ),
        EvalTask(
            id='T12_zero_hit_self_healing',
            category='error_recovery',
            title='Diagnose 0-hit misplaced detector after fold mirror, auto-focus fix, and summarize',
            prompt=(
                'In `broken_bench.ope.json`, detector `CCD` currently receives 0 rays because it was misplaced on the unreflected axis. '
                'Automatically realign/focus `CCD` saving the repaired model to `fixed_bench.ope.json`, run `trace` (`--detail hits`) '
                'on `fixed_bench.ope.json` saving `fixed_trace.json`, and run `postprocess` on `fixed_trace.json` saving Markdown summary `fixed_summary.md`.'
            ),
            stage_fn=_stage_broken_bench,
            oracle_cmds=lambda d: [
                ['auto-focus', str(d / 'broken_bench.ope.json'), '--detector', 'CCD', '--out', str(d / 'fixed_bench.ope.json'), '--force'],
                ['trace', str(d / 'fixed_bench.ope.json'), '--detail', 'hits', '--out', str(d / 'fixed_trace.json'), '--force'],
                ['postprocess', str(d / 'fixed_trace.json'), '--format', 'markdown', '--out', str(d / 'fixed_summary.md'), '--force'],
            ],
            grade_fn=_grade_t12,
        ),
    ]


# ---------------------------------------------------------------------------
# Staging, Grading, Oracle Runner & OpenAI-Compatible Benchmark Harness
# ---------------------------------------------------------------------------

def stage_eval_suite(workdir: Path) -> dict[str, Any]:
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    tasks = build_eval_tasks()
    entries = []
    for t in tasks:
        td = workdir / t.id
        td.mkdir(parents=True, exist_ok=True)
        t.stage_fn(td)
        staged_files = sorted(p.name for p in td.iterdir() if p.is_file())
        entries.append(dict(
            id=t.id,
            category=t.category,
            title=t.title,
            workdir=str(td),
            staged_files=staged_files,
            prompt=t.prompt,
        ))
    manifest = dict(
        schema='ope-small-llm-eval-manifest-v1',
        task_count=len(entries),
        tasks=entries,
    )
    _write_json(workdir / 'tasks_manifest.json', manifest)
    return manifest


def grade_eval_suite(workdir: Path, *, model_name: str = 'unknown') -> dict[str, Any]:
    workdir = Path(workdir).resolve()
    tasks = build_eval_tasks()
    rows = []
    by_cat: dict[str, dict[str, int]] = {}
    passed_count = 0

    for t in tasks:
        td = workdir / t.id
        try:
            ok, details = t.grade_fn(td) if td.is_dir() else (False, {'reason': 'Task directory missing'})
        except Exception as exc:
            ok, details = False, {'reason': f'Grader exception: {type(exc).__name__}: {exc}'}
        if ok:
            passed_count += 1
        cat = by_cat.setdefault(t.category, {'passed': 0, 'total': 0})
        cat['total'] += 1
        if ok:
            cat['passed'] += 1
        rows.append(dict(
            id=t.id,
            category=t.category,
            title=t.title,
            passed=bool(ok),
            details=details,
        ))

    total = len(tasks)
    return dict(
        schema='ope-small-llm-eval-report-v1',
        model=model_name,
        passed=passed_count,
        total=total,
        pass_at_1=round(passed_count / max(total, 1), 4),
        by_category={k: dict(passed=v['passed'], total=v['total'], rate=round(v['passed'] / v['total'], 4)) for k, v in by_cat.items()},
        tasks=rows,
    )


def format_eval_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# OPE Small-LLM Pass@1 Benchmark Report (`{report['model']}`)",
        '',
        f"- **Overall Pass@1**: **{report['passed']} / {report['total']} ({report['pass_at_1'] * 100:.1f}%)**",
        '',
        '## Category Breakdown',
        '',
        '| Category | Passed | Rate |',
        '| :--- | :---: | :---: |',
    ]
    for cat, st in report.get('by_category', {}).items():
        lines.append(f"| `{cat}` | {st['passed']} / {st['total']} | {st['rate'] * 100:.1f}% |")
    lines.extend([
        '',
        '## Per-Task Results',
        '',
        '| Task ID | Category | Status | Physical Verification Details |',
        '| :--- | :--- | :---: | :--- |',
    ])
    for r in report.get('tasks', []):
        badge = 'PASS' if r['passed'] else 'FAIL'
        det = json.dumps(r['details'], ensure_ascii=False)
        lines.append(f"| `{r['id']}` | `{r['category']}` | **{badge}** | `{det}` |")
    return '\n'.join(lines) + '\n'


def run_oracle_self_test() -> dict[str, Any]:
    """Run all 12 reference CLI solutions in Process and verify 12/12 PASS."""
    from .cli import main as cli_main
    import contextlib

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        wd = Path(td)
        stage_eval_suite(wd)
        for t in build_eval_tasks():
            task_dir = wd / t.id
            for argv in t.oracle_cmds(task_dir):
                out_b, err_b = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out_b), contextlib.redirect_stderr(err_b):
                    rc = cli_main(argv)
                if rc != 0:
                    raise RuntimeError(f"Oracle command failed for {t.id}: argv={argv} rc={rc} stderr={err_b.getvalue()}")
        rep = grade_eval_suite(wd, model_name='reference-cli-oracle')
        rep['elapsed_s'] = round(time.perf_counter() - t0, 3)
        return rep


def _call_openai_chat(api_base: str, api_key: str, payload: dict[str, Any], timeout_s: int = 120) -> dict[str, Any]:
    url = api_base.rstrip('/') + '/chat/completions'
    headers = {'Content-Type': 'application/json'}
    if api_key:
        headers['Authorization'] = f'Bearer {api_key}'
    req = urllib.request.Request(url, data=json.dumps(payload).encode('utf-8'), headers=headers, method='POST')
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode('utf-8'))


def run_openai_agent_benchmark(
    *,
    api_base: str,
    model: str,
    api_key: str = '',
    workdir: Path | None = None,
    max_steps: int = 6,
) -> dict[str, Any]:
    """Evaluate any OpenAI-compatible small LLM (Ollama / vLLM / Cloud Flash) via `run_ope_cli` tool."""
    src_root = Path(__file__).resolve().parents[1]
    own_tmp = tempfile.TemporaryDirectory() if workdir is None else None
    wd = Path(own_tmp.name) if own_tmp is not None else Path(workdir).resolve()
    try:
        stage_eval_suite(wd)
        sys_prompt = (
            'You are an optical simulation agent testing Optical Path Explorer (OPE). '
            'Solve the task in the current working directory using the `run_ope_cli` tool, which invokes `ope-optics <args>`. '
            'Tip: call `schema <command>` (e.g. `schema add-element`, `schema zmx-to-ope`, `schema interferometry`) if unsure of flags. '
            'Always pass `--force` when writing outputs. Stop as soon as all requested output files are created.'
        )
        tools_spec = [{
            'type': 'function',
            'function': {
                'name': 'run_ope_cli',
                'description': 'Execute `ope-optics` CLI arguments inside the current task directory (do NOT include `optics.cmd` or `ope-optics` prefix).',
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'args': {'type': 'string', 'description': 'CLI arguments string, e.g. "examples keplerian_expander --format model --out kep.ope.json --force"'},
                    },
                    'required': ['args'],
                },
            },
        }]
        env = dict(os.environ)
        env['PYTHONPATH'] = str(src_root)

        step_logs: dict[str, Any] = {}
        t0 = time.perf_counter()
        for t in build_eval_tasks():
            td = wd / t.id
            staged = [p.name for p in td.iterdir() if p.is_file()]
            msgs: list[dict[str, Any]] = [
                {'role': 'system', 'content': sys_prompt},
                {'role': 'user', 'content': f'Files in current directory: {staged}\n\nTask:\n{t.prompt}'},
            ]
            calls_made = []
            for _ in range(max_steps):
                resp = _call_openai_chat(api_base, api_key, {
                    'model': model,
                    'messages': msgs,
                    'tools': tools_spec,
                    'temperature': 0.0,
                })
                msg = resp['choices'][0]['message']
                msgs.append(msg)
                tcalls = msg.get('tool_calls') or []
                if not tcalls:
                    break
                for tc in tcalls:
                    fn_args = json.loads(tc['function']['arguments'] or '{}')
                    raw_cli = str(fn_args.get('args', '')).strip()
                    argv = shlex.split(raw_cli, posix=(os.name != 'nt'))
                    if argv and argv[0] in ('optics.cmd', '.\\optics.cmd', './optics.cmd', 'ope-optics'):
                        argv = argv[1:]
                    proc = subprocess.run([sys.executable, '-m', 'ope_optics', *argv], cwd=td, env=env, capture_output=True, text=True, timeout=90)
                    combined = (proc.stdout + ('\n' + proc.stderr if proc.stderr else '')).strip()
                    if len(combined) > 4000:
                        combined = combined[:4000] + '\n...[truncated]'
                    calls_made.append({'args': raw_cli, 'rc': proc.returncode})
                    msgs.append({
                        'role': 'tool',
                        'tool_call_id': tc['id'],
                        'content': json.dumps({'returncode': proc.returncode, 'output': combined}),
                    })
            step_logs[t.id] = calls_made

        rep = grade_eval_suite(wd, model_name=model)
        rep['elapsed_s'] = round(time.perf_counter() - t0, 3)
        for row in rep['tasks']:
            row['cli_calls'] = step_logs.get(row['id'], [])
        return rep
    finally:
        if own_tmp is not None:
            own_tmp.cleanup()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog='python -m ope_optics.agent_eval', description='12-task Small-LLM Pure-Simulation Pass@1 Benchmark Suite')
    sub = p.add_subparsers(dest='mode', required=True)

    s_ora = sub.add_parser('oracle', help='Run reference CLI solutions across all 12 tasks and verify 12/12 PASS')
    s_ora.add_argument('--out', type=Path, help='Optional JSON report output path')
    s_ora.add_argument('--out-md', type=Path, help='Optional Markdown report output path')

    s_stg = sub.add_parser('stage', help='Stage all 12 isolated task folders and tasks_manifest.json')
    s_stg.add_argument('--workdir', type=Path, required=True, help='Target benchmark workspace directory')

    s_grd = sub.add_parser('grade', help='Grade staged task folders using deterministic physical oracles')
    s_grd.add_argument('--workdir', type=Path, required=True, help='Staged benchmark workspace directory')
    s_grd.add_argument('--model-name', default='external-agent', help='Model identifier recorded in scorecard')
    s_grd.add_argument('--out', type=Path, help='Optional JSON report output path')
    s_grd.add_argument('--out-md', type=Path, help='Optional Markdown report output path')

    s_oai = sub.add_parser('openai', help='Run benchmark against an OpenAI-compatible chat endpoint')
    s_oai.add_argument('--api-base', required=True, help='Base URL, e.g. http://localhost:11434/v1')
    s_oai.add_argument('--model', required=True, help='Model name, e.g. qwen2.5-coder:7b')
    s_oai.add_argument('--api-key-env', default='OPENAI_API_KEY', help='Environment variable holding API key')
    s_oai.add_argument('--workdir', type=Path, help='Optional persistent directory for task artifacts')
    s_oai.add_argument('--max-steps', type=int, default=6, help='Max CLI tool-calling turns per task')
    s_oai.add_argument('--out', type=Path, help='Optional JSON report output path')
    s_oai.add_argument('--out-md', type=Path, help='Optional Markdown report output path')

    args = p.parse_args(argv)
    if args.mode == 'stage':
        manifest = stage_eval_suite(args.workdir)
        print(json.dumps({'ok': True, 'workdir': str(Path(args.workdir).resolve()), 'task_count': manifest['task_count']}))
        return 0

    if args.mode == 'oracle':
        rep = run_oracle_self_test()
    elif args.mode == 'grade':
        rep = grade_eval_suite(args.workdir, model_name=args.model_name)
    else:
        api_key = os.environ.get(args.api_key_env, '')
        rep = run_openai_agent_benchmark(api_base=args.api_base, model=args.model, api_key=api_key, workdir=args.workdir, max_steps=args.max_steps)

    if getattr(args, 'out', None):
        _write_json(args.out, rep)
    if getattr(args, 'out_md', None):
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(format_eval_markdown(rep), encoding='utf-8')
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0 if rep['passed'] == rep['total'] else 1


if __name__ == '__main__':
    sys.exit(main())
