"""Atomic staged publishing for verified Zemax (.zmx) prescriptions."""
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .exchange_coatings import canonicalize_exchange_coatings, require_fidelity


@dataclass(frozen=True)
class PreparedZmxExport:
    prescription: dict
    coating_transfer: dict


def prepare_zmx_export(exchange, *, strict=False):
    """Prepare one validated prescription and coating report for both ZMX writers."""
    if isinstance(exchange, PreparedZmxExport):
        prepared = exchange
    else:
        from .interchange import validate
        prescription, report = canonicalize_exchange_coatings(validate(exchange))
        prepared = PreparedZmxExport(prescription, report)
    require_fidelity(prepared.coating_transfer, strict)
    return prepared


def _commit_staged(stage: Path, target: Path, force: bool) -> None:
    if force:
        os.replace(stage, target)
    elif os.name == 'nt':
        # Windows MoveFileW (os.rename) atomically fails with FileExistsError if target already exists.
        os.rename(stage, target)
    else:
        os.link(stage, target)
        os.unlink(stage)


@contextmanager
def staged_file(target, *, force=True):
    """Write to a temp file beside `target` and atomically publish only if the block succeeds."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix='.ope-zmx-') as folder:
        stage = Path(folder) / target.name
        yield stage
        _commit_staged(stage, target, force=force)


def publish_zmx(target, exchange, builder, *, force=False, strict=False, **options):
    """Validate coating fidelity, canonicalize row tokens, build/reopen staged file, and atomically publish `target`."""
    target = Path(target)
    prepared = prepare_zmx_export(exchange, strict=strict)
    if target.exists() and (not force or not target.is_file()):
        raise FileExistsError(f'Output exists: {target}')
    with staged_file(target, force=force) as staged:
        built = builder(staged, prepared, **options)
    built['coating_transfer'] = prepared.coating_transfer
    return built
