"""Zemax (.zmx) low-level token/transform helpers and cached .AGF glass catalog parser."""
import math
import os
import re
from pathlib import Path
import numpy as np
from .interchange import text

_ZMX_TOKEN_RE = re.compile(r'"[^"]*"|\S+')


def _tokenize_zmx(line):
    return _ZMX_TOKEN_RE.findall(line)


def _apply_cb_transform(cur_p, cur_R, dx, dy, tx, ty, tz, order):
    if int(order) == 0:
        p_new = cur_p + cur_R @ np.array([float(dx), float(dy), 0.0])
        R_new = cur_R @ (_rx(float(tx)) @ _ry(float(ty)) @ _rz(float(tz)))
    else:
        R_new = cur_R @ (_rz(float(tz)) @ _ry(float(ty)) @ _rx(float(tx)))
        p_new = cur_p + R_new @ np.array([float(dx), float(dy), 0.0])
    return p_new, R_new


# Embedded Sellmeier/Schott formulas for common laser/interferometer glasses when no .AGF directory is installed.
# Format: (formula_id, [c0, c1, ...]) with wavelength in micrometers.
BUILTIN_GLASSES = {
    # CDGM H-K9L (official CDGM.AGF Sellmeier 1 -> formula 2)
    'H-K9L': ('CDGM.AGF', 2, [0.614555251, 0.0145987884, 0.656775017, 0.00287769588, 1.02699346, 107.653051]),
    # Corning 7980 Fused Silica (official CORNING.AGF Sellmeier 1 -> formula 2)
    'C79-80': ('CORNING.AGF', 2, [0.683740494, 0.00460352869, 0.420323613, 0.0133968856, 0.58502748, 64.4932732]),
    'SILICA': ('MISC.AGF', 2, [0.6961663, 0.00467914826, 0.4079426, 0.0135120631, 0.8974794, 97.9340025]),
    'F_SILICA': ('MISC.AGF', 2, [0.6961663, 0.00467914826, 0.4079426, 0.0135120631, 0.8974794, 97.9340025]),
    'JGS1': ('MISC.AGF', 2, [0.6961663, 0.00467914826, 0.4079426, 0.0135120631, 0.8974794, 97.9340025]),
    # Schott N-BK7 (Sellmeier 1 -> formula 2)
    'N-BK7': ('SCHOTT.AGF', 2, [1.03961212, 0.00600069867, 0.231792344, 0.0200179144, 1.01046945, 103.560653]),
    'BK7': ('SCHOTT.AGF', 2, [1.03961212, 0.00600069867, 0.231792344, 0.0200179144, 1.01046945, 103.560653]),
    # CaF2 (Sellmeier 1 -> formula 2)
    'CAF2': ('MISC.AGF', 2, [0.5675888, 0.00252643, 0.4710914, 0.01007833, 3.8484723, 1200.556]),
}


def _clean_zero(v):
    return 0.0 if abs(v) < 1e-13 else float(v)


def _fmt(v):
    return text(_clean_zero(float(v)))


def _rx(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])


def _ry(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def _rz(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def _matrix_from_ope_euler(degrees):
    x, y, z = degrees
    return _rz(z) @ _ry(y) @ _rx(x)


def _ope_euler_from_matrix(R):
    cb = math.hypot(float(R[0, 0]), float(R[1, 0]))
    if cb > 1e-12:
        rx = math.atan2(float(R[2, 1]), float(R[2, 2]))
        ry = math.atan2(-float(R[2, 0]), cb)
        rz = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        ry = math.pi / 2.0 if float(R[2, 0]) < 0 else -math.pi / 2.0
        rx = math.atan2(-float(R[1, 2]), float(R[1, 1]))
        rz = 0.0
    return [_clean_zero(math.degrees(rx)), _clean_zero(math.degrees(ry)), _clean_zero(math.degrees(rz))]


def _eval_agf_formula(formula_id, cd, lam_um):
    w = float(lam_um)
    w2 = w * w
    c = list(cd) + [0.0] * max(0, 12 - len(cd))
    if formula_id == 1:  # Schott
        n2 = c[0] + c[1] * w2 + c[2] / w2 + c[3] / (w2 ** 2) + c[4] / (w2 ** 3) + c[5] / (w2 ** 4)
        return math.sqrt(max(1.0, n2))
    if formula_id == 2:  # Sellmeier 1
        n2 = 1.0 + c[0] * w2 / (w2 - c[1]) + c[2] * w2 / (w2 - c[3]) + c[4] * w2 / (w2 - c[5])
        return math.sqrt(max(1.0, n2))
    if formula_id == 3:  # Herzberger
        L = 1.0 / (w2 - 0.028)
        return c[0] + c[1] * L + c[2] * L * L + c[3] * w2 + c[4] * (w2 ** 2) + c[5] * (w2 ** 3)
    if formula_id == 4:  # Sellmeier 2
        n2 = 1.0 + c[0] + c[1] * w2 / (w2 - c[2] ** 2) + c[3] * w2 / (w2 - c[4] ** 2)
        return math.sqrt(max(1.0, n2))
    if formula_id == 5:  # Conrady
        return c[0] + c[1] / w + c[2] / (w ** 3.5)
    if formula_id == 6:  # Sellmeier 3
        n2 = 1.0 + c[0] * w2 / (w2 - c[1]) + c[2] * w2 / (w2 - c[3]) + c[4] * w2 / (w2 - c[5]) + c[6] * w2 / (w2 - c[7])
        return math.sqrt(max(1.0, n2))
    if formula_id == 7:  # Handbook of Optics 1
        n2 = c[0] + c[1] / (w2 - c[2]) - c[3] * w2
        return math.sqrt(max(1.0, n2))
    if formula_id == 8:  # Handbook of Optics 2
        n2 = c[0] + c[1] * w2 / (w2 - c[2]) - c[3] * w2
        return math.sqrt(max(1.0, n2))
    if formula_id == 9:  # Sellmeier 4
        n2 = c[0] + c[1] * w2 / (w2 - c[2]) + c[3] * w2 / (w2 - c[4])
        return math.sqrt(max(1.0, n2))
    if formula_id == 10:  # Extended 1
        n2 = c[0] + c[1] * w2 + c[2] / w2 + c[3] / (w2 ** 2) + c[4] / (w2 ** 3) + c[5] / (w2 ** 4) + c[6] / (w2 ** 5) + c[7] / (w2 ** 6)
        return math.sqrt(max(1.0, n2))
    if formula_id == 11:  # Sellmeier 5
        n2 = 1.0 + c[0] * w2 / (w2 - c[1]) + c[2] * w2 / (w2 - c[3]) + c[4] * w2 / (w2 - c[5]) + c[6] * w2 / (w2 - c[7]) + c[8] * w2 / (w2 - c[9])
        return math.sqrt(max(1.0, n2))
    if formula_id == 12:  # Extended 2
        n2 = c[0] + c[1] * w2 + c[2] / w2 + c[3] / (w2 ** 2) + c[4] / (w2 ** 3) + c[5] / (w2 ** 4) + c[6] * (w2 ** 2) + c[7] * (w2 ** 3)
        return math.sqrt(max(1.0, n2))
    if formula_id == 13:  # Extended 3
        n2 = c[0] + c[1] * w2 + c[2] * (w2 ** 2) + c[3] / w2 + c[4] / (w2 ** 2) + c[5] / (w2 ** 3) + c[6] / (w2 ** 4) + c[7] / (w2 ** 5) + c[8] / (w2 ** 6)
        return math.sqrt(max(1.0, n2))
    raise ValueError(f'Unsupported AGF dispersion formula {formula_id}')


def _agf_search_dirs(extra_dir=None):
    dirs = []
    if extra_dir:
        dirs.append(Path(extra_dir))
    env_dir = os.environ.get('OPE_AGF_DIR')
    if env_dir:
        dirs.append(Path(env_dir))
    home = Path.home()
    dirs.extend([
        home / 'Documents' / 'Zemax' / 'Glasscat',
        home / 'OneDrive' / 'Documents' / 'Zemax' / 'Glasscat',
    ])
    ansys_root = Path(r'C:\Program Files\ANSYS Inc')
    if ansys_root.is_dir():
        for p in sorted(ansys_root.glob('v*/Zemax OpticStudio/Glasscat'), reverse=True):
            dirs.append(p)
    return [d for d in dirs if d.is_dir()]

_AGF_FILE_CACHE: dict[tuple[str, int, int], dict[str, tuple[str, int, list[float]]]] = {}


def _parse_single_agf_file(path: Path) -> dict[str, tuple[str, int, list[float]]]:
    try:
        st = path.stat()
        cache_key = (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return {}
    cached = _AGF_FILE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    entries: dict[str, tuple[str, int, list[float]]] = {}
    try:
        txt = path.read_text(encoding='latin1', errors='ignore')
    except OSError:
        return entries
    cur_name = None
    cur_formula = None
    fname = path.name
    for line in txt.splitlines():
        s = line.strip()
        if s.startswith('NM '):
            parts = s.split()
            if len(parts) >= 3:
                cur_name = parts[1].upper()
                try:
                    cur_formula = int(float(parts[2]))
                except ValueError:
                    cur_formula = None
        elif s.startswith('CD ') and cur_name and cur_formula:
            if cur_name not in entries:
                vals = []
                for tok in s.split()[1:]:
                    try:
                        vals.append(float(tok))
                    except ValueError:
                        break
                if vals:
                    entries[cur_name] = (fname, cur_formula, vals)
            cur_name = None
    if len(_AGF_FILE_CACHE) > 128:
        _AGF_FILE_CACHE.clear()
    _AGF_FILE_CACHE[cache_key] = entries
    return entries


def _load_agf_catalog(catalogs=(), agf_dir=None):
    db = {}
    dirs = _agf_search_dirs(agf_dir)
    if not dirs:
        return db
    wanted = [c.upper() for c in catalogs] if catalogs else None
    agf_files = []
    seen_stems = set()
    for d in dirs:
        for f in sorted(d.glob('*.[aA][gG][fF]')):
            stem = f.stem.upper()
            if (wanted is None or stem in wanted) and stem not in seen_stems:
                agf_files.append((stem, f))
                seen_stems.add(stem)
    for d in dirs:
        for f in sorted(d.glob('*.[aA][gG][fF]')):
            stem = f.stem.upper()
            if stem not in seen_stems:
                agf_files.append((stem, f))
                seen_stems.add(stem)
    for _, path in agf_files:
        for gname, entry in _parse_single_agf_file(path).items():
            if gname not in db:
                db[gname] = entry
    return db


def _model_glass_index(nd, vd, dpgf, lam_um):
    """OpticStudio Conrady Model Glass dispersion law n(lam) = n0 + A/lam + B/lam^3.5.

    Matches Ansys Zemax OpticStudio Model Glass (Nd, Vd, dPgF) to < 1e-7 across 436-1014 nm
    using OpticStudio's 4-decimal Fraunhofer lines (d=0.5876, F=0.4861, C=0.6563, g=0.4358 um)
    and Schott normal-line partial dispersion P_gF = 0.6438 - 0.001682 * Vd + dPgF.
    """
    nd = float(nd); vd = float(vd); dpgf = float(dpgf or 0.0)
    if vd <= 1e-6:
        return nd
    pgf = (0.6438 - 0.001682 * vd) + dpgf
    lam_d, lam_F, lam_C, lam_g = 0.5876, 0.4861, 0.6563, 0.4358
    dfc = (nd - 1.0) / vd
    dgf = pgf * dfc
    M = np.array([
        [1.0 / lam_F - 1.0 / lam_C, (lam_F ** -3.5) - (lam_C ** -3.5)],
        [1.0 / lam_g - 1.0 / lam_F, (lam_g ** -3.5) - (lam_F ** -3.5)],
    ], dtype=float)
    a_c, b_c = np.linalg.solve(M, np.array([dfc, dgf], dtype=float))
    n0 = nd - a_c / lam_d - b_c * (lam_d ** -3.5)
    w = float(lam_um)
    return float(n0 + a_c / w + b_c * (w ** -3.5))


def _read_zmx_lines(path):
    raw = Path(path).read_bytes()
    if raw.startswith(b'\xff\xfe'):
        text = raw.decode('utf-16-le', errors='replace')
    elif raw.startswith(b'\xfe\xff'):
        text = raw.decode('utf-16-be', errors='replace')
    elif b'\x00' in raw[:200]:
        text = raw.decode('utf-16-le', errors='replace')
    else:
        text = raw.decode('utf-8-sig', errors='replace')
    return text.lstrip('\ufeff').splitlines()


_NOTE_LINE_RE = re.compile(r'^NOTE\s+(\d+)(?:\s(.*))?$', re.IGNORECASE)


def read_zmx_note_lines(path):
    """Read complete `NOTE 0` header lines directly from a `.zmx` file on disk (bypasses ZOS-API ~4 KB truncation)."""
    notes = []
    for raw_line in _read_zmx_lines(path):
        stripped = raw_line.strip()
        if stripped.upper().startswith('SURF '):
            break
        m = _NOTE_LINE_RE.match(raw_line.rstrip('\r\n'))
        if m and int(m.group(1)) == 0:
            txt = (m.group(2) or '').rstrip('\r\n')
            if txt:
                notes.append(txt)
    return notes


def replace_zmx_note_lines(path, all_notes):
    """Replace header `NOTE` lines in a UTF-16LE `.zmx` file when ZOS-API `TitleNotes.Notes` truncates at ~4 KB."""
    target = Path(path)
    lines = _read_zmx_lines(target)
    clean_notes = [str(ln).strip() for ln in (all_notes or []) if ln and str(ln).strip()]
    note_block = []
    for idx_n, ln in enumerate(clean_notes):
        if idx_n > 0:
            note_block.append('NOTE 4')
        note_block.append(f'NOTE 0 {ln}')
    out_lines = []
    in_header = True
    inserted = False
    for raw_line in lines:
        stripped = raw_line.strip()
        upper = stripped.upper()
        if in_header and upper.startswith('SURF '):
            if not inserted and note_block:
                out_lines.extend(note_block)
                inserted = True
            in_header = False
        if in_header and _NOTE_LINE_RE.match(raw_line.rstrip('\r\n')):
            if not inserted and note_block:
                out_lines.extend(note_block)
                inserted = True
            continue
        out_lines.append(raw_line)
        if in_header and not inserted and upper.startswith('NAME'):
            if note_block:
                out_lines.extend(note_block)
            inserted = True
    target.write_bytes(('\ufeff' + '\r\n'.join(out_lines) + '\r\n').encode('utf-16-le'))


def _reflect_vec(k, n):
    k = np.asarray(k, float); n = np.asarray(n, float)
    return k - 2.0 * float(np.dot(k, n)) * n


def _snell_vec(k, n, n1, n2):
    k = np.asarray(k, float); n = np.asarray(n, float)
    if float(np.dot(k, n)) < 0.0:
        n = -n
    c1 = float(np.dot(k, n))
    eta = n1 / n2
    disc = 1.0 - eta * eta * (1.0 - c1 * c1)
    if disc <= 0.0:
        return _reflect_vec(k, n)
    out = eta * k + (math.sqrt(disc) - eta * c1) * n
    return out / np.linalg.norm(out)
