"""ZMX surface coating token mapping, default COATING.DAT verification, and provenance codec."""
import base64
import copy
import json
import math
import re
import zlib

from .anisotropic_grin import validate_coating_spec

# Exact I.<digits> ideal coatings shipped in OpticStudio default COATING.DAT.
STANDARD_ZEMAX_COATING_DAT_IDEAL = frozenset({
    'I.0', 'I.05', 'I.50', 'I.95', 'I.98', 'I.99', 'I.995', 'I.99999999',
})
# Exact default OpticStudio COATING.DAT entries with analytical/TMM equivalents in OPE.
STANDARD_ZEMAX_COATING_DAT_DEFINED = STANDARD_ZEMAX_COATING_DAT_IDEAL | frozenset({'AR'})

PROVENANCE_PREFIX = 'OPE_COATING_PROVENANCE_V1 '
PROVENANCE_TRUNCATED_ID = '__OPE_PROVENANCE_TRUNCATED__'
_PROVENANCE_CHUNK_LEN = 120
_PROVENANCE_MAX_DECOMPRESSED = 8 * 1024 * 1024
_LABEL_KEYS = ('source_coating', 'zmx_name', 'name')


def _is_standard_mgf2_ar(spec):
    if not isinstance(spec, dict) or str(spec.get('type', '')).strip().lower() != 'multilayer':
        return False
    layers = spec.get('layers') or []
    if len(layers) != 1:
        return False
    l0 = layers[0]
    return (
        abs(float(l0.get('n', 0.0)) - 1.38) < 1e-3
        and abs(float(l0.get('k', 0.0))) < 1e-6
        and abs(float(l0.get('thickness_nm', 0.0)) - (550.0 / (4.0 * 1.38))) < 0.2
    )


def is_default_catalog_token(token):
    """Return True if `token` is defined in default OpticStudio COATING.DAT and supported by OPE."""
    tok = format_ope_coating_to_zmx(token)
    return bool(tok and tok.upper() in STANDARD_ZEMAX_COATING_DAT_DEFINED)


def parse_zmx_coating_to_ope(name, *, catalog_only=False):
    """Map Zemax COAT tokens to OPE per-face coating specs without fabricating proprietary stacks.

    When `catalog_only=True` (external `.zmx` import), only entries actually shipped in OpticStudio's
    default `COATING.DAT` (`STANDARD_ZEMAX_COATING_DAT_DEFINED`) are resolved.
    When `catalog_only=False` (default, explicit OPE CLI/API shorthand like `--coating I.96`),
    arbitrary `I.<digits>` and ideal-AR aliases are also parsed.
    """
    raw = str(name or '').strip()
    if not raw or raw == '-':
        return None
    upper = raw.upper()
    if catalog_only and upper not in STANDARD_ZEMAX_COATING_DAT_DEFINED:
        return None
    if upper in ('IDEAL_AR', 'AR_IDEAL', 'THIN_AR', 'NO_REFL'):
        return dict(type='ideal_ar')
    if upper == 'AR':
        return dict(type='multilayer', layers=[dict(n=1.38, k=0.0, thickness_nm=round(550.0 / (4.0 * 1.38), 6))])
    m = re.fullmatch(r'I\.(\d+)', upper)
    if m:
        trans = float('0.' + m.group(1))
        if trans >= 1.0 - 2e-8:
            return dict(type='ideal_ar')
        refl = max(0.0, min(1.0, 1.0 - trans))
        return dict(type='scalar', reflectance=round(refl, 10), transmittance=round(trans, 10))
    return None


def _explicit_coating_labels(coating):
    """Return ordered unique whitespace-free explicit label strings from a coating dict."""
    if not isinstance(coating, dict):
        return []
    labels, seen = [], set()
    for k in _LABEL_KEYS:
        val = coating.get(k)
        if isinstance(val, str):
            tok = val.strip()
            if tok and tok != '-' and not any(ch.isspace() for ch in tok) and tok.upper() not in seen:
                labels.append(tok)
                seen.add(tok.upper())
    return labels


def _physics_coating_to_zmx(coating):
    """Map an OPE coating dict's physical parameters (ignoring label fields) to a Zemax COAT token."""
    if not isinstance(coating, dict):
        return None
    ctype = str(coating.get('type', '')).strip().lower()
    if ctype == 'ideal_ar':
        return 'I.99999999'
    if ctype == 'scalar':
        r = float(coating.get('reflectance', 0.0))
        t = float(coating.get('transmittance', max(0.0, 1.0 - r)))
        if t >= 1.0 - 0.5e-8:
            return 'I.99999999'
        if t <= 1e-9:
            return 'I.0'
        frac = f'{t:.8f}'.split('.')[1].rstrip('0')
        return 'I.50' if frac == '5' else f'I.{frac or "0"}'
    if _is_standard_mgf2_ar(coating):
        return 'AR'
    return None


def format_ope_coating_to_zmx(coating):
    """Format an OPE coating spec (or raw Zemax COAT string) to its canonical Zemax `COAT` token.

    Physical parameters always take precedence over label keys (`name`, `zmx_name`, `source_coating`),
    and conflicting built-in labels on unrepresentable stacks are suppressed.
    """
    if coating is None:
        return None
    if isinstance(coating, str):
        tok = coating.strip()
        if not tok or tok == '-' or any(ch.isspace() for ch in tok):
            return None
        return tok.upper() if tok.upper() in STANDARD_ZEMAX_COATING_DAT_DEFINED else tok
    if not isinstance(coating, dict):
        return None
    phys_token = _physics_coating_to_zmx(coating)
    if phys_token is not None:
        return phys_token
    labels = _explicit_coating_labels(coating)
    if labels and parse_zmx_coating_to_ope(labels[0], catalog_only=False) is None:
        return labels[0]
    return None


def _loss(key, source, destination):
    return dict(property=key, source=source, destination=destination)


def catalog_loss_for_token(token, *, for_export=True):
    """Single source of truth for default COATING.DAT coverage diagnostics on a COAT token."""
    tok = format_ope_coating_to_zmx(token) or str(token or '').strip()
    if not tok or tok.upper() in STANDARD_ZEMAX_COATING_DAT_DEFINED:
        return None
    if parse_zmx_coating_to_ope(tok, catalog_only=False) is not None:
        return _loss('coating_catalog_definition', tok, 'not in default OpticStudio COATING.DAT')
    return _loss('catalog_response', tok, 'external catalog' if for_export else None)


def summarize(surfaces, direction):
    statuses = {row['status'] for row in surfaces}
    status = next((s for s in ('lossy', 'unresolved') if s in statuses),
                  'preserved' if surfaces else 'not_applicable')
    return dict(direction=direction, status=status, strict_ok=status in ('preserved', 'not_applicable'),
                surfaces=surfaces)


def _same_zmx_token(a, b):
    ta = format_ope_coating_to_zmx(a)
    tb = format_ope_coating_to_zmx(b)
    if ta is None or tb is None:
        return ta is None and tb is None
    return ta.upper() == tb.upper()


def _append_unique_loss(losses, new_loss):
    if not isinstance(new_loss, dict):
        return
    sig = (new_loss.get('property'), str(new_loss.get('source')), str(new_loss.get('destination')))
    existing = {
        (l.get('property'), str(l.get('source')), str(l.get('destination')))
        for l in losses if isinstance(l, dict)
    }
    if sig not in existing:
        losses.append(copy.deepcopy(new_loss))


def import_face(sid, token, applied):
    """Import a Zemax COAT token strictly against default OpticStudio COATING.DAT definitions."""
    tok = format_ope_coating_to_zmx(token) or str(token or '').strip()
    spec = parse_zmx_coating_to_ope(tok, catalog_only=True)
    cat_loss = catalog_loss_for_token(tok, for_export=False)
    if spec is None or cat_loss is not None:
        loss = cat_loss or _loss('catalog_response', tok, None)
        return None, dict(surface_id=sid, zmx_token=tok, status='unresolved', active=False, losses=[loss])
    if not applied:
        return spec, dict(surface_id=sid, zmx_token=tok, status='unresolved', active=False,
                          losses=[_loss('active_coating', tok, None)])
    return spec, dict(surface_id=sid, zmx_token=tok, status='preserved', active=True, losses=[])


def _resolve_export_token(physics, labels, original_token):
    """Choose the canonical ZMX COAT token for a validated OPE coating spec."""
    phys_token = _physics_coating_to_zmx(physics)
    if phys_token is not None:
        if original_token and parse_zmx_coating_to_ope(original_token, catalog_only=True) == physics:
            return format_ope_coating_to_zmx(original_token), phys_token, None
        return phys_token, phys_token, None
    named = labels[0] if labels else None
    if named is not None and parse_zmx_coating_to_ope(named, catalog_only=False) is not None:
        # Never let a user label like name="AR" or name="I.50" masquerade as a different built-in coating.
        return None, None, named
    return named, None, named


def _eval_scalar_export(spec, token):
    """Compute scalar/ideal_ar power projection, physics losses, and status."""
    kind = spec['type']
    r0 = float(spec.get('reflectance', 0.))
    t0 = float(spec.get('transmittance', 1. - r0))
    a0 = max(0., 1. - r0 - t0)
    t1 = float('0.' + token[2:]) if token and re.fullmatch(r'I\.\d+', token.upper()) else 1.
    r1 = 1. - t1
    power = dict(source=dict(R=r0, T=t0, A=a0), projected=dict(R=r1, T=t1, A=0.))
    tol = 2e-8 if (kind == 'ideal_ar' and token and token.upper() == 'I.99999999') else 1e-12
    losses = []
    for key, a, b in [('reflectance', r0, r1), ('transmittance', t0, t1), ('absorptance', a0, 0.)]:
        if not math.isclose(a, b, rel_tol=0., abs_tol=tol):
            losses.append(_loss(key, a, b))
    for key, pwr in [('reflection_phase_rad', r0), ('transmission_phase_rad', t0)]:
        if pwr > 0 and spec.get(key) is not None and (key == 'reflection_phase_rad' or abs(math.remainder(spec[key], 2 * math.pi)) > 1e-12):
            losses.append(_loss(key, spec[key], 'implicit interface convention'))
    has_physics_loss = bool(losses)
    cat_loss = catalog_loss_for_token(token, for_export=True)
    if cat_loss is not None:
        losses.append(cat_loss)
    status = 'lossy' if has_physics_loss else ('unresolved' if losses else 'preserved')
    return status, losses, power


def _label_conflict_losses(physics, labels, target_token):
    """Detect explicit label keys whose Zemax meaning contradicts the declared physical coating."""
    if not labels:
        return []
    phys_norm = validate_coating_spec(physics)
    conflicts = []
    for lbl in labels:
        lbl_parsed = parse_zmx_coating_to_ope(lbl, catalog_only=False)
        if lbl_parsed is not None and validate_coating_spec(lbl_parsed) != phys_norm:
            conflicts.append(_loss('coating_name_conflict', lbl, target_token))
    return conflicts


def export_face(sid, spec, original_token=None):
    """Map an OPE coating to a Zemax COAT token and verify physical fidelity, name conflicts, and COATING.DAT coverage."""
    if spec is None:
        token = format_ope_coating_to_zmx(original_token) if original_token else None
        if not token:
            return None, None
        losses = [_loss('active_coating', None, token)]
        cat_loss = catalog_loss_for_token(token, for_export=True)
        if cat_loss is not None and cat_loss['property'] == 'coating_catalog_definition':
            losses.append(cat_loss)
        return token, dict(surface_id=sid, zmx_token=token, status='unresolved', losses=losses)

    labels = _explicit_coating_labels(spec)
    spec = validate_coating_spec(spec)
    kind = spec['type']
    physics = {k: v for k, v in spec.items() if k not in _LABEL_KEYS}
    token, phys_token, named_token = _resolve_export_token(physics, labels, original_token)

    mapped = parse_zmx_coating_to_ope(token, catalog_only=False)
    row = dict(surface_id=sid, source_type=kind, zmx_token=token, status='preserved', losses=[])
    if mapped is None:
        row['status'] = 'unresolved' if token else 'lossy'
        quantities = {
            'multilayer': ('layer_stack', 'complex_response'),
            'smm': ('complex_coefficient_table',),
            'scalar': ('reflectance', 'transmittance', 'absorptance', 'interface_phase'),
            'ideal_ar': ('reflectance', 'transmittance'),
        }[kind]
        dst_note = 'external catalog' if token else (f'conflicting built-in name {named_token!r} suppressed' if named_token else None)
        row['losses'].extend(_loss(key, 'specified in OPE', dst_note) for key in quantities)
    elif kind == 'multilayer':
        if not (_is_standard_mgf2_ar(spec) and token and token.upper() == 'AR'):
            row['status'] = 'lossy'
            row['losses'].extend([
                _loss('layer_stack', spec.get('layers'), token),
                _loss('complex_response', 'specified in OPE', token),
            ])
    elif kind in ('scalar', 'ideal_ar') and mapped['type'] in ('scalar', 'ideal_ar'):
        status, losses, power = _eval_scalar_export(spec, token)
        row['status'], row['losses'], row['power'] = status, losses, power
    else:
        row['status'] = 'lossy'
        row['losses'].append(_loss('complex_response', kind, mapped['type']))

    if phys_token is not None:
        for conflict in _label_conflict_losses(physics, labels, token):
            _append_unique_loss(row['losses'], conflict)
            if row['status'] == 'preserved':
                row['status'] = 'unresolved'
    return token, row


class CoatingTransferError(ValueError):
    def __init__(self, report):
        self.report = report
        rows = ', '.join(row['surface_id'] for row in report['surfaces'] if row['status'] != 'preserved')
        super().__init__(f'Strict coating transfer rejected {rows}: {report["status"]}')


def require_fidelity(report, strict):
    if strict and not report['strict_ok']:
        raise CoatingTransferError(report)


def encode_coating_provenance(report):
    """Encode non-preserved coating transfer entries into compressed NOTE-safe ASCII lines (`b64z:`) for `.zmx`."""
    if not isinstance(report, dict):
        return []
    affected = [
        r for r in (report.get('surfaces') or [])
        if isinstance(r, dict) and r.get('surface_id') and r.get('status') not in ('preserved', 'not_applicable', None)
    ]
    if not affected:
        return []
    records = []
    for r in affected:
        rec = {
            'surface_id': str(r['surface_id']),
            'zmx_token': format_ope_coating_to_zmx(r.get('zmx_token')),
            'status': str(r['status']),
            'losses': copy.deepcopy(r.get('losses') or []),
        }
        if r.get('source_type') is not None:
            rec['source_type'] = str(r['source_type'])
        if r.get('power') is not None:
            rec['power'] = copy.deepcopy(r['power'])
        if r.get('provenance_corrupted') or r['surface_id'] == PROVENANCE_TRUNCATED_ID:
            rec['provenance_corrupted'] = True
        records.append(rec)
    raw_json = json.dumps({'v': 1, 'surfaces': records}, ensure_ascii=True, separators=(',', ':'), allow_nan=False)
    compressed = zlib.compress(raw_json.encode('utf-8'), level=9)
    payload = 'b64z:' + base64.urlsafe_b64encode(compressed).decode('ascii')
    chunks = [payload[i:i + _PROVENANCE_CHUNK_LEN] for i in range(0, len(payload), _PROVENANCE_CHUNK_LEN)]
    total = len(chunks)
    return [f'{PROVENANCE_PREFIX}{idx}/{total} {chunk}' for idx, chunk in enumerate(chunks, 1)]


def _iter_note_lines(notes):
    if notes is None:
        return []
    if isinstance(notes, str):
        raw_lines = notes.splitlines()
    else:
        raw_lines = []
        for item in notes:
            if item is not None:
                raw_lines.extend(str(item).splitlines())
    return [ln.strip() for ln in raw_lines if ln and ln.strip()]


def strip_provenance_notes(notes):
    """Return user NOTE lines with any prior OPE coating provenance lines removed."""
    tag = PROVENANCE_PREFIX.strip()
    return [ln for ln in _iter_note_lines(notes) if not ln.startswith(tag)]


def _strict_urlsafe_b64decode(b64_str):
    if not b64_str or not re.fullmatch(r'[A-Za-z0-9_-]+=*', b64_str):
        raise ValueError('Invalid base64url alphabet in provenance payload')
    unpadded = b64_str.rstrip('=')
    if len(unpadded) % 4 == 1:
        raise ValueError('Truncated base64url provenance payload')
    padded = unpadded + '=' * (-len(unpadded) % 4)
    return base64.urlsafe_b64decode(padded.encode('ascii'))


def _corrupted_provenance_map(reason):
    return {
        PROVENANCE_TRUNCATED_ID: dict(
            surface_id=PROVENANCE_TRUNCATED_ID,
            zmx_token=None,
            status='unresolved',
            losses=[_loss('provenance_truncated', str(reason), 'incomplete or corrupted OPE_COATING_PROVENANCE_V1 NOTE lines')],
            upstream_export_loss=True,
            provenance_corrupted=True,
            note=f'Embedded OPE_COATING_PROVENANCE_V1 NOTE lines are truncated or corrupted ({reason}); coating fidelity cannot be verified',
        )
    }


def decode_coating_provenance(notes):
    """Decode embedded `OPE_COATING_PROVENANCE_V1` NOTE lines (`b64z:`, legacy `b64:`, or JSON) into `{surface_id: record}`.

    Never silently returns `{}` if `OPE_COATING_PROVENANCE_V1` lines exist but are truncated or corrupted:
    instead returns a `PROVENANCE_TRUNCATED_ID` `unresolved` diagnostic record so `inspect` and `--strict` flag it.
    """
    tag = PROVENANCE_PREFIX.strip()
    prov_lines = [ln for ln in _iter_note_lines(notes) if ln.startswith(tag)]
    if not prov_lines:
        return {}

    chunks, expected_total, direct_payload = {}, None, None
    for ln in prov_lines:
        if not ln.startswith(PROVENANCE_PREFIX):
            return _corrupted_provenance_map('truncated provenance header')
        body = ln[len(PROVENANCE_PREFIX):]
        m = re.match(r'^(\d+)/(\d+) (\S+)$', body)
        if m:
            if direct_payload is not None:
                return _corrupted_provenance_map('mixed chunked and unchunked provenance lines')
            idx, total, slice_text = int(m.group(1)), int(m.group(2)), m.group(3)
            if total < 1 or not (1 <= idx <= total):
                return _corrupted_provenance_map(f'invalid chunk index {idx}/{total}')
            if expected_total is not None and total != expected_total:
                return _corrupted_provenance_map(f'mismatched chunk totals ({expected_total} vs {total})')
            if idx in chunks and chunks[idx] != slice_text:
                return _corrupted_provenance_map(f'conflicting duplicate chunk {idx}/{total}')
            expected_total = total
            chunks[idx] = slice_text
        elif body.startswith(('b64z:', 'b64:', '{')):
            if chunks or (direct_payload is not None and direct_payload != body):
                return _corrupted_provenance_map('conflicting provenance lines')
            direct_payload = body
        else:
            return _corrupted_provenance_map('malformed provenance line')

    if expected_total is not None:
        if len(chunks) != expected_total or any(i not in chunks for i in range(1, expected_total + 1)):
            return _corrupted_provenance_map(f'incomplete chunks ({len(chunks)}/{expected_total})')
        payload = ''.join(chunks[i] for i in range(1, expected_total + 1))
    else:
        payload = direct_payload

    if not payload:
        return _corrupted_provenance_map('empty provenance payload')

    try:
        if payload.startswith('b64z:'):
            raw_bytes = _strict_urlsafe_b64decode(payload[5:])
            decomp = zlib.decompressobj()
            json_bytes = decomp.decompress(raw_bytes, _PROVENANCE_MAX_DECOMPRESSED)
            if decomp.unconsumed_tail or not decomp.eof:
                return _corrupted_provenance_map('incomplete or oversized compressed payload')
            json_text = json_bytes.decode('utf-8')
        elif payload.startswith('b64:'):
            json_text = _strict_urlsafe_b64decode(payload[4:]).decode('utf-8')
        else:
            json_text = payload
        doc = json.loads(json_text)
    except (ValueError, TypeError, zlib.error, UnicodeDecodeError):
        return _corrupted_provenance_map('corrupted base64/zlib/JSON payload')

    if not isinstance(doc, dict) or doc.get('v') != 1 or not isinstance(doc.get('surfaces'), list) or not doc['surfaces']:
        return _corrupted_provenance_map('invalid provenance document schema')

    out = {}
    for rec in doc['surfaces']:
        if not isinstance(rec, dict) or not rec.get('surface_id'):
            return _corrupted_provenance_map('invalid surface entry in provenance document')
        sid = str(rec['surface_id'])
        entry = dict(
            surface_id=sid,
            zmx_token=format_ope_coating_to_zmx(rec.get('zmx_token')),
            status=str(rec.get('status', 'lossy')),
            losses=copy.deepcopy(rec.get('losses') or []),
            **({'source_type': rec['source_type']} if rec.get('source_type') is not None else {}),
            **({'power': copy.deepcopy(rec['power'])} if rec.get('power') is not None else {}),
        )
        if rec.get('provenance_corrupted') or sid == PROVENANCE_TRUNCATED_ID:
            entry['upstream_export_loss'] = True
            entry['provenance_corrupted'] = True
        out[sid] = entry
    return out


def verify_coating_provenance(notes, readback):
    """Check that the saved ZMX carries every expected coating loss and its values."""
    expected = decode_coating_provenance(notes)
    actual = readback.get('metadata', {}).get('upstream_coating_provenance') or {}
    if actual != expected:
        raise ValueError('ZMX readback coating provenance mismatch')


def export_token_face(sid, token):
    """Evaluate a raw Zemax COAT string strictly against default OpticStudio COATING.DAT definitions."""
    tok = format_ope_coating_to_zmx(token)
    if not tok:
        return None
    cat_loss = catalog_loss_for_token(tok, for_export=True)
    if cat_loss is not None:
        return dict(surface_id=sid, zmx_token=tok, status='unresolved', losses=[cat_loss])
    return dict(surface_id=sid, zmx_token=tok, status='preserved', losses=[])


def apply_upstream_provenance(row, prov_rec):
    """Merge upstream OPE->ZMX export loss provenance onto a surface transfer row when the COAT token matches."""
    if not isinstance(prov_rec, dict) or not _same_zmx_token(row.get('zmx_token'), prov_rec.get('zmx_token')):
        return row
    out = copy.deepcopy(row)
    prov_status = str(prov_rec.get('status', 'lossy'))
    if prov_status == 'lossy' or (prov_status == 'unresolved' and out.get('status') == 'preserved'):
        out['status'] = prov_status
    existing = list(out.get('losses') or [])
    for loss in (prov_rec.get('losses') or []):
        _append_unique_loss(existing, loss)
    out['losses'] = existing
    out['upstream_export_loss'] = True
    if prov_rec.get('source_type') is not None and 'source_type' not in out:
        out['source_type'] = prov_rec['source_type']
    if prov_rec.get('power') is not None and 'power' not in out:
        out['power'] = copy.deepcopy(prov_rec['power'])
    lost_names = ', '.join(dict.fromkeys(
        str(l.get('property')) for l in existing if isinstance(l, dict) and l.get('property')
    ))
    note = f"Carries prior OPE->ZMX export loss on {out['surface_id']}" + (f" ({lost_names})" if lost_names else '')
    if not out.get('note'):
        out['note'] = note
    elif note not in out['note']:
        out['note'] = f"{out['note']}; {note}"
    return out


def spec_matches_projected_token(spec, zmx_token):
    """Return True if an OPE coating spec still matches the projected lossless ZMX token (or both None)."""
    expected = parse_zmx_coating_to_ope(zmx_token, catalog_only=False) if zmx_token else None
    if expected is None:
        return spec is None
    if spec is None:
        return False
    try:
        norm = validate_coating_spec(spec)
        exp_norm = validate_coating_spec(expected)
    except Exception:
        return False
    physics = {k: v for k, v in norm.items() if k not in _LABEL_KEYS}
    return physics == exp_norm


def is_surface_unrepaired(current_spec, *, zmx_token, active, upstream_export_loss=False, original_token=None):
    """Shared truth-table for whether an imported degraded/unresolved surface coating remains unrepaired in OPE."""
    if current_spec is None:
        if upstream_export_loss and not active and original_token is not None and not _same_zmx_token(original_token, zmx_token):
            return False
        return True
    if upstream_export_loss:
        return spec_matches_projected_token(current_spec, zmx_token)
    return bool(active)


def _model_face_coatings(model):
    from .coated_interface import coating_spec
    out = {}
    for el in model.get('elements') or []:
        if not el.get('enabled', True):
            continue
        et = el.get('type')
        ep = el.get('parameters') or {}
        if et == 'interface':
            spec = coating_spec(ep.get('interaction') or {})
            if spec is not None:
                out[el['id']] = spec
        elif et == 'mirror':
            spec = coating_spec(ep)
            if spec is not None:
                out[el['id']] = spec
        elif et in ('lens', 'plate'):
            cf = ep.get('coating_front', coating_spec(ep))
            cb = ep.get('coating_back', coating_spec(ep))
            if cf is not None:
                out[f"{el['id']}_front"] = cf
            if cb is not None:
                out[f"{el['id']}_back"] = cb
    return out


def _evaluate_exchange_row(row, supplied_by_id, upstream_prov):
    """Compute the live coating transfer entry for a single exchange row."""
    sid = row['id']
    coating = row.get('coating')
    prov = upstream_prov.get(sid)
    if isinstance(coating, dict):
        _, entry = export_face(sid, coating)
        if entry is not None and prov is not None and spec_matches_projected_token(coating, prov.get('zmx_token')):
            entry = apply_upstream_provenance(entry, prov)
        return entry

    tok = format_ope_coating_to_zmx(coating)
    sup = supplied_by_id.get(sid)
    if tok is not None:
        if sup is not None and _same_zmx_token(sup.get('zmx_token'), tok):
            entry = copy.deepcopy(sup)
            entry['zmx_token'] = tok
            cat_loss = catalog_loss_for_token(tok, for_export=True)
            if cat_loss is not None:
                entry['losses'] = list(entry.get('losses') or [])
                _append_unique_loss(entry['losses'], cat_loss)
                if entry.get('status') == 'preserved':
                    entry['status'] = 'unresolved'
        else:
            entry = export_token_face(sid, tok)
        if prov is not None and _same_zmx_token(prov.get('zmx_token'), tok):
            entry = apply_upstream_provenance(entry, prov)
        return entry

    if sup is not None and sup.get('zmx_token') is None:
        entry = copy.deepcopy(sup)
        if prov is not None and prov.get('zmx_token') is None:
            entry = apply_upstream_provenance(entry, prov)
        return entry
    if prov is not None and prov.get('zmx_token') is None:
        return apply_upstream_provenance(dict(surface_id=sid, zmx_token=None, status='preserved', losses=[]), prov)
    return None


def exchange_report(exchange):
    """Compute the live coating-transfer report from current exchange rows, COATING.DAT rules, and provenance."""
    meta = exchange.get('metadata') or {}
    supplied = meta.get('coating_transfer')
    supplied_by_id = (
        {
            srow['surface_id']: srow
            for srow in (supplied.get('surfaces') or [])
            if isinstance(srow, dict) and srow.get('surface_id')
        }
        if isinstance(supplied, dict)
        else {}
    )
    rows = exchange.get('rows') or []
    has_dict_coating = any(isinstance(r.get('coating'), dict) for r in rows if isinstance(r, dict))
    is_ope_export = has_dict_coating or (isinstance(supplied, dict) and supplied.get('direction') == 'ope_to_zmx')
    upstream_prov = meta.get('upstream_coating_provenance') or {}
    if not upstream_prov and meta.get('native_notes'):
        upstream_prov = decode_coating_provenance(meta.get('native_notes'))
    surfaces = [
        entry for row in rows
        if (entry := _evaluate_exchange_row(row, supplied_by_id, upstream_prov)) is not None
    ]
    seen_ids = {s['surface_id'] for s in surfaces}
    for sid, rec in {**supplied_by_id, **upstream_prov}.items():
        if sid not in seen_ids and isinstance(rec, dict) and (sid == PROVENANCE_TRUNCATED_ID or rec.get('provenance_corrupted')):
            surfaces.append(copy.deepcopy(rec))
            seen_ids.add(sid)
    return summarize(surfaces, 'ope_to_zmx' if is_ope_export else 'zmx_catalog_names')


def canonicalize_exchange_coatings(exchange):
    """Return `(canonical_exchange, report)` where every row's `coating` equals the report's exact `zmx_token`.

    Single source of truth across strict validation, pure-Python `.zmx` writing,
    native ZOS-API building, and readback checks.
    """
    report = exchange_report(exchange)
    canon = copy.deepcopy(exchange)
    token_by_id = {
        s['surface_id']: format_ope_coating_to_zmx(s.get('zmx_token'))
        for s in (report.get('surfaces') or [])
        if isinstance(s, dict) and s.get('surface_id')
    }
    for row in canon.get('rows') or []:
        tok = token_by_id.get(row['id'])
        if tok:
            row['coating'] = tok
        else:
            row.pop('coating', None)
    canon.setdefault('metadata', {})['coating_transfer'] = report
    return canon, report


def inspection_report(model):
    """Compute the live inspection coating-transfer status for an OPE model."""
    metadata = model.get('metadata', {})
    upstream_prov = metadata.get('upstream_coating_provenance') or {}
    if not upstream_prov and metadata.get('native_notes'):
        upstream_prov = decode_coating_provenance(metadata.get('native_notes'))
    corrupt_rows = [
        copy.deepcopy(rec) for sid, rec in upstream_prov.items()
        if isinstance(rec, dict) and (sid == PROVENANCE_TRUNCATED_ID or rec.get('provenance_corrupted'))
    ]
    transfer = metadata.get('coating_transfer')
    if transfer is None and metadata.get('surface_coatings'):
        actions = {e['id']: e.get('parameters', {}).get('interaction', {}) for e in model['elements']}
        rows = [import_face(sid, token, bool(actions.get(sid, {}).get('coating')))[1]
                for sid, token in metadata['surface_coatings'].items()]
        transfer = summarize(rows, 'zmx_to_ope')
    if transfer is None:
        if corrupt_rows:
            transfer = summarize(corrupt_rows, 'zmx_to_ope')
        else:
            return dict(status='not_applicable', affected_surfaces=[])
    current_coatings = _model_face_coatings(model)
    live_rows = []
    seen_ids = set()
    for r in transfer.get('surfaces', []):
        if not isinstance(r, dict):
            continue
        if r.get('surface_id'):
            seen_ids.add(r['surface_id'])
        if r.get('surface_id') and r.get('status') != 'preserved':
            sid = r['surface_id']
            if not is_surface_unrepaired(
                current_coatings.get(sid),
                zmx_token=r.get('zmx_token'),
                active=bool(r.get('active')),
                upstream_export_loss=bool(r.get('upstream_export_loss')),
            ):
                live_rows.append(dict(surface_id=sid, zmx_token=r.get('zmx_token'), status='preserved', active=True, losses=[]))
                continue
        live_rows.append(r)
    for crow in corrupt_rows:
        if crow['surface_id'] not in seen_ids:
            live_rows.append(crow)
    summary = summarize(live_rows, transfer.get('direction', 'zmx_to_ope'))
    affected = [r for r in summary.get('surfaces', []) if r.get('status') != 'preserved']
    return dict(status=summary.get('status', 'not_applicable'), affected_surfaces=affected)
