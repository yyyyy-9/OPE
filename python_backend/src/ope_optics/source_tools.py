"""Portable extended-source configuration for the CLI and MCP.

CSV weights are integrated powers of samples. Embed rows in the saved model
so later runs and request hashes never depend on a mutable external file.
"""
import copy
import csv
import io
import json
import math
from pathlib import Path

from .optical_model import normalize, project_model

COLUMNS = {
    'table': ('ax_mrad', 'ay_mrad', 'weight'),
    'rays': ('x_mm', 'y_mm', 'ax_mrad', 'ay_mrad', 'weight'),
}


def read_distribution(path):
    rows = []
    kind = None
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        for n, row in enumerate(csv.reader(stream, strict=True), 1):
            cells = tuple(x.strip() for x in row)
            if not cells or (len(cells) == 1 and not cells[0]):
                continue
            if kind is None:
                kind = next((k for k, cols in COLUMNS.items() if len(cols) == len(cells)), None)
                if kind is None:
                    raise ValueError('Expected CSV columns ax_mrad,ay_mrad,weight optionally preceded by x_mm,y_mm')
                if tuple(x.lower() for x in cells) == COLUMNS[kind]:
                    continue
            try:
                values = list(map(float, cells))
                if len(values) != len(COLUMNS[kind]) or not all(map(math.isfinite, values)) or values[-1] < 0:
                    raise ValueError
            except ValueError as exc:
                raise ValueError(f'Invalid source CSV row {n}. Expected {COLUMNS[kind]} with nonnegative power') from exc
            rows.append(values)
    if not rows or not any(r[-1] > 0 for r in rows):
        raise ValueError('Source CSV needs positive total power')
    return kind, rows


def configure(raw, settings=None, csv_path=None):
    """Edit the active model on a copy and return its diagnostics."""
    from .extended_source import source_diagnostics
    doc = copy.deepcopy(raw)
    active = project_model(doc)
    model = normalize(active)
    src = model['illumination']
    if settings is not None:
        if not isinstance(settings, dict):
            raise ValueError('Expected illumination overrides as a JSON object')
        unknown = set(settings) - set(src) - {'extended','fields','field_type','wavelengths_nm',
                                                'wavelength_weights','sampling','rings','cone_half_angle_rad'}
        if unknown:
            raise ValueError('Unknown illumination keys: ' + ', '.join(sorted(unknown)))
        src.update(copy.deepcopy(settings))
        if src.get('extended') is None:
            src.pop('extended', None)
    if csv_path is not None:
        try:
            kind, rows = read_distribution(csv_path)
        except csv.Error as exc:
            raise ValueError(f'Invalid source CSV: {exc}') from exc
        ext = src.setdefault('extended', {})
        if not isinstance(ext, dict):
            raise ValueError('extended must be an object')
        for key in ('table','rays','width','angle_samples','cutoff_sigma'):
            ext.pop(key, None)
        ext.update(angular=kind, **{kind: rows})
        if kind == 'rays':
            for key in ('spatial','waist_mm','order','sampler','seed','intensity_map','separable'):
                ext.pop(key, None)
        src.update(divergence_x_mrad=0., divergence_y_mrad=0.)
    model = normalize(model)
    src = model['illumination']
    active.update(model)
    diagnostic = source_diagnostics(src) if 'extended' in src else dict(profile='legacy', width='full')
    return doc, dict(model_id=model['id'], source_diagnostics=diagnostic)


def run_files(input_path, *, settings=None, csv_path=None, model_out=None, samples_out=None, force=False):
    from .api_cli import read, write
    if (settings is not None or csv_path is not None) and not model_out:
        raise ValueError('Supply --model-out (MCP out_path) to save the configured model')
    outputs = [Path(x).resolve() for x in (model_out, samples_out) if x]
    if len(set(outputs)) != len(outputs) or (csv_path and Path(csv_path).resolve() in outputs):
        raise ValueError('Choose distinct CSV and model paths')
    if samples_out and (Path(samples_out).resolve() == Path(input_path).resolve()):
        raise ValueError('Choose a separate CSV output')
    if not force and any(p.exists() for p in outputs):
        raise FileExistsError('Output exists. Use --force to overwrite')
    doc, report = configure(read(str(input_path)), settings, csv_path)
    if samples_out:
        from .extended_source import angular_modes
        src = project_model(doc)['illumination']
        if 'extended' not in src:
            raise ValueError('Sample export requires illumination.extended')
        kind = 'rays' if src['extended'].get('angular') == 'rays' else 'table'
        rows = angular_modes(src)
        if kind == 'rays':
            positions = (r[:2] for r in src['extended']['rays'] if r[-1] > 0)
            rows = (xy + list(a) for xy,a in zip(positions,rows,strict=True))
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator='\n')
        writer.writerow(COLUMNS[kind])
        writer.writerows(rows)
        report['samples_file'] = write(samples_out, buf.getvalue(), force)
    if model_out:
        report['model_file'] = write(model_out, json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=2)+'\n', force)
    return report
